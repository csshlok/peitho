import json
import logging
import re
import sqlite3
from threading import Event, Thread
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, StringConstraints, model_validator

from .archive import EVIDENCE_FIELDS
from .detection import Detector, normalized
from .manifest import creator_handle, source_text
from .store import VISIBLE, Store, fingerprint, now

LOG = logging.getLogger(__name__)
BATCH = 12
Tier = Literal["organic_mention", "possible_commercial", "disclosed"]
Status = Literal["pending", "needs_review", "approved", "dismissed"]
Label = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=96)
]
Handle = Annotated[
    str, StringConstraints(strip_whitespace=True, pattern=r"^@?[A-Za-z0-9_.]{1,30}$")
]


class ReviewConflict(ValueError):
    pass


class Brand(BaseModel, extra="forbid"):
    name: Label
    aliases: list[Label] = Field(default_factory=list, max_length=20)
    handles: list[Handle] = Field(default_factory=list, max_length=12)


class Profile(BaseModel, extra="forbid"):
    brand: Brand
    category: Label
    competitors: list[Brand] = Field(default_factory=list, max_length=40)

    @model_validator(mode="after")
    def distinct_aliases(self):
        names, handles = set(), set()
        source_text(self.category)
        for brand in (self.brand, *self.competitors):
            own_names = {
                normalized(source_text(name)) for name in (brand.name, *brand.aliases)
            }
            own_handles = {handle.removeprefix("@").lower() for handle in brand.handles}
            if "" in own_names or any(
                not re.search(r"[a-z0-9_]", value) for value in own_handles
            ):
                raise ValueError(
                    "Every brand name, alias, and handle needs searchable text."
                )
            if own_names & names or own_handles & handles:
                raise ValueError(
                    "Brand names, aliases, and handles must identify one brand in this profile."
                )
            names.update(own_names)
            handles.update(own_handles)
        return self


class ProfileUpdate(Profile):
    version: int = Field(strict=True, ge=1, le=2**63 - 1)


class ReviewAction(BaseModel, extra="forbid"):
    action: Literal["approve", "dismiss", "edit"]
    version: int = Field(strict=True, ge=1, le=2**63 - 1)
    previous_review_id: int | None = Field(
        default=None, strict=True, ge=1, le=2**63 - 1
    )
    note: str = Field(default="", max_length=2_000)
    tier: Tier | None = None

    @model_validator(mode="after")
    def edit_fields(self):
        self.note = source_text(self.note)
        if self.tier is not None and self.action != "edit":
            raise ValueError("Only an edit can change the reviewed tier.")
        if self.action == "edit" and not (self.tier or self.note):
            raise ValueError("Supply a tier or note when editing.")
        return self


FINDING_ROWS = """
    FROM findings f JOIN brand_profiles bp ON bp.id=f.profile_id JOIN posts post ON post.id=f.post_id
    JOIN review_sources src ON src.post_id=f.post_id
    LEFT JOIN finding_reviews r ON r.id=(SELECT id FROM finding_reviews
        WHERE finding_id=f.id ORDER BY id DESC LIMIT 1)
"""
FRESH = "(f.source_revision=src.revision AND f.profile_version=bp.version)"
STATUS = f"""CASE
    WHEN NOT {FRESH} OR (r.id IS NOT NULL AND r.finding_version<>f.version) THEN 'needs_review'
    WHEN r.action='approve' THEN 'approved' WHEN r.action='dismiss' THEN 'dismissed'
    ELSE 'pending' END"""
EFFECTIVE_TIER = f"CASE WHEN {FRESH} AND r.finding_version=f.version THEN r.effective_tier ELSE f.tier END"
FINDING_COLUMNS = f"""
    f.*, bp.public_id AS profile_key, {FRESH} AS fresh,
    {STATUS} AS status, {EFFECTIVE_TIER} AS effective_tier,
    r.id AS review_id, r.finding_version AS reviewed_version, r.action AS action, r.note AS note
"""


def public_profile(row):
    return {
        "id": row["public_id"],
        "version": row["version"],
        **json.loads(row["config"]),
    }


def public_finding(row):
    return {
        **json.loads(row["snapshot"]),
        "id": row["public_id"],
        "profile_id": row["profile_key"],
        "version": row["version"],
        "active": bool(row["active"]),
        "fresh": bool(row["fresh"]),
        "status": row["status"],
        "effective_tier": row["effective_tier"],
        "review": (
            {
                "id": row["review_id"],
                "version": row["reviewed_version"],
                "action": row["action"],
                "note": row["note"],
            }
            if row["review_id"]
            else None
        ),
    }


class Reviews:
    def __init__(self, store: Store):
        self.store = store
        self.stopping = Event()
        self.thread = None

    def start(self):
        self.thread = Thread(target=self.run, name="peitho-findings", daemon=True)
        self.thread.start()

    def stop(self):
        self.stopping.set()
        if self.thread:
            self.thread.join()

    def run(self):
        while not self.stopping.is_set():
            try:
                if self.step():
                    continue
            except (sqlite3.Error, OSError):
                LOG.warning("Finding indexing will retry after a local archive error.")
            self.stopping.wait(0.15)

    @staticmethod
    def profile_row(db, key):
        row = db.execute(
            "SELECT * FROM brand_profiles WHERE public_id=?", (key,)
        ).fetchone()
        if row is None:
            raise LookupError("Brand profile could not be found.")
        return row

    def profiles(self, after, limit):
        with self.store.connect(read_only=True) as db:
            rows = db.execute(
                "SELECT * FROM brand_profiles WHERE id>? ORDER BY id LIMIT ?",
                (after, limit + 1),
            ).fetchall()
        return {
            "items": [public_profile(row) for row in rows[:limit]],
            "next_after": rows[limit - 1]["id"] if len(rows) > limit else None,
        }

    def profile(self, key):
        with self.store.connect(read_only=True) as db:
            db.execute("BEGIN")
            row = self.profile_row(db, key)
            pending = db.execute(
                "SELECT COUNT(*) FROM review_sources WHERE revision>?",
                (row["scanned_through"],),
            ).fetchone()[0]
        return {**public_profile(row), "posts_pending": pending}

    def save_profile(self, profile, key=None):
        config = profile.model_dump_json(exclude={"version"})
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if key is None:
                key = "brand_" + uuid4().hex
                db.execute(
                    "INSERT INTO brand_profiles (public_id, config) VALUES (?,?)",
                    (key, config),
                )
            else:
                old = self.profile_row(db, key)
                if old["version"] != profile.version:
                    raise ReviewConflict(
                        "Brand profile changed. Reload its current version before updating."
                    )
                if config != old["config"]:
                    db.execute(
                        """
                        UPDATE brand_profiles SET config=?, version=version+1, scanned_through=0 WHERE id=?
                    """,
                        (config, old["id"]),
                    )
            return public_profile(self.profile_row(db, key))

    def step(self):
        with self.store.connect(read_only=True) as db:
            db.execute("BEGIN")
            clock = db.execute(
                "SELECT revision FROM review_clock WHERE slot=1"
            ).fetchone()[0]
            profile = db.execute(
                """
                SELECT * FROM brand_profiles WHERE scanned_through<? ORDER BY scanned_through,id LIMIT 1
            """,
                (clock,),
            ).fetchone()
            if not profile:
                return False
            detector = Detector.compile(json.loads(profile["config"]))
            posts = db.execute(
                """
                SELECT src.*, post.public_id, post.creator, post.published_on, post.permalink
                FROM review_sources src JOIN posts post ON post.id=src.post_id
                WHERE src.revision>? ORDER BY src.revision LIMIT ?
            """,
                (profile["scanned_through"], BATCH),
            ).fetchall()
            work = []
            for post in posts:
                passages = db.execute(
                    f"""
                    SELECT {EVIDENCE_FIELDS} FROM passages p JOIN posts post ON post.id=p.post_id
                    LEFT JOIN media ON media.id=p.media_id WHERE p.post_id=? AND {VISIBLE} ORDER BY p.id
                """,
                    (post["post_id"],),
                )
                work.append((post, detector.scan(passages)))
                if self.stopping.is_set():
                    return False

        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            through = posts[-1]["revision"] if posts else clock
            if (
                self.stopping.is_set()
                or not db.execute(
                    """
                UPDATE brand_profiles SET scanned_through=? WHERE id=? AND version=? AND scanned_through=?
            """,
                    (
                        through,
                        profile["id"],
                        profile["version"],
                        profile["scanned_through"],
                    ),
                ).rowcount
            ):
                return False
            for post, matches in work:
                current = db.execute(
                    "SELECT revision FROM review_sources WHERE post_id=?",
                    (post["post_id"],),
                ).fetchone()
                if current and current[0] == post["revision"]:
                    self.publish(db, profile, post, matches)
        return True

    @staticmethod
    def publish(db, profile, post, matches):
        for brand, item in matches.items():
            snapshot = {
                **item,
                "post_id": post["public_id"],
                "creator": post["creator"],
                "published_on": post["published_on"],
                "permalink": post["permalink"],
            }
            signature = fingerprint(snapshot)
            key = "finding_" + fingerprint(
                profile["public_id"], post["public_id"], brand
            )
            db.execute(
                """
                INSERT INTO findings (public_id, profile_id, post_id, brand_key, tier,
                                      profile_version, source_revision, signature, snapshot)
                VALUES (?,?,?,?,?,?,?,?,?)
                ON CONFLICT(profile_id, post_id, brand_key) DO UPDATE SET
                    version=findings.version+(findings.signature<>excluded.signature OR findings.active=0),
                    tier=excluded.tier, profile_version=excluded.profile_version,
                    source_revision=excluded.source_revision, signature=excluded.signature,
                    snapshot=excluded.snapshot, active=1
            """,
                (
                    key,
                    profile["id"],
                    post["post_id"],
                    brand,
                    item["tier"],
                    profile["version"],
                    post["revision"],
                    signature,
                    json.dumps(snapshot, ensure_ascii=False),
                ),
            )
        db.execute(
            """
            UPDATE findings SET active=0, version=version+1, profile_version=?, source_revision=?
            WHERE profile_id=? AND post_id=? AND active=1
              AND (profile_version<>? OR source_revision<>?)
        """,
            (
                profile["version"],
                post["revision"],
                profile["id"],
                post["post_id"],
                profile["version"],
                post["revision"],
            ),
        )

    def list(
        self,
        profile,
        creator,
        after,
        limit,
        tier=None,
        status=None,
        include_inactive=False,
        *,
        start=None,
        end=None,
    ):
        if start and end and start > end:
            raise ValueError("start date must be on or before end date")
        filters = ["f.profile_id=?", "f.id>?"]
        with self.store.connect(read_only=True) as db:
            db.execute("BEGIN")
            profile_id = self.profile_row(db, profile)["id"]
            params = [profile_id, after]
            if creator is not None:
                filters.append("post.creator=?")
                params.append(creator_handle(creator))
            for clause, value in (
                ("post.published_on>=?", start),
                ("post.published_on<=?", end),
            ):
                if value is not None:
                    filters.append(clause)
                    params.append(value.isoformat())
            if tier:
                filters.append(f"{EFFECTIVE_TIER}=?")
                params.append(tier)
            if status:
                filters.append(f"{STATUS}=?")
                params.append(status)
            if not include_inactive:
                filters.append("f.active=1")
            rows = db.execute(
                f"SELECT {FINDING_COLUMNS} {FINDING_ROWS} WHERE {' AND '.join(filters)} ORDER BY f.id LIMIT ?",
                (*params, limit + 1),
            ).fetchall()
        return {
            "items": [public_finding(row) for row in rows[:limit]],
            "next_after": rows[limit - 1]["id"] if len(rows) > limit else None,
        }

    @staticmethod
    def finding_row(db, key):
        row = db.execute(
            f"SELECT {FINDING_COLUMNS} {FINDING_ROWS} WHERE f.public_id=?", (key,)
        ).fetchone()
        if not row:
            raise LookupError("Finding could not be found.")
        return row

    def finding(self, key):
        with self.store.connect(read_only=True) as db:
            return public_finding(self.finding_row(db, key))

    def summary(self, profile, creator):
        with self.store.connect(read_only=True) as db:
            db.execute("BEGIN")
            row = self.profile_row(db, profile)
            where = f"""f.profile_id=? AND post.creator=? AND f.active=1 AND {FRESH}
                AND {STATUS}<>'dismissed' AND json_extract(f.snapshot,'$.brand.role')='competitor'"""
            params = (row["id"], creator_handle(creator))
            counts = {
                item["tier"]: item["count"]
                for item in db.execute(
                    f"""
                SELECT {EFFECTIVE_TIER} AS tier, COUNT(*) AS count {FINDING_ROWS}
                WHERE {where} GROUP BY {EFFECTIVE_TIER}
            """,
                    params,
                )
            }
            latest = {}
            for tier in ("disclosed", "possible_commercial"):
                found = db.execute(
                    f"""
                    SELECT {FINDING_COLUMNS} {FINDING_ROWS} WHERE {where} AND {EFFECTIVE_TIER}=?
                    ORDER BY post.published_on DESC, f.id DESC LIMIT 1
                """,
                    (*params, tier),
                ).fetchone()
                latest[tier] = public_finding(found) if found else None
            pending = db.execute(
                """
                SELECT COUNT(*) FROM posts JOIN review_sources s ON posts.id=s.post_id
                WHERE posts.creator=? AND s.revision>?
            """,
                (params[1], row["scanned_through"]),
            ).fetchone()[0]
        return {
            "counts": counts,
            "latest_disclosed": latest["disclosed"],
            "latest_possible": latest["possible_commercial"],
            "posts_pending": pending,
        }

    def perform(self, key, change):
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self.finding_row(db, key)
            if (
                not row["fresh"]
                or not row["active"]
                or change.version != row["version"]
                or change.previous_review_id != row["review_id"]
            ):
                raise ReviewConflict(
                    "Finding or review changed. Reload the current finding before reviewing."
                )
            effective = change.tier or row["effective_tier"]
            note = change.note or (
                row["note"] or "" if row["reviewed_version"] == row["version"] else ""
            )
            db.execute(
                """
                INSERT INTO finding_reviews (finding_id, finding_version, action, note, effective_tier, created_at, snapshot)
                VALUES (?,?,?,?,?,?,?)
            """,
                (
                    row["id"],
                    row["version"],
                    change.action,
                    note,
                    effective,
                    now(),
                    row["snapshot"],
                ),
            )
            return public_finding(self.finding_row(db, key))

    def history(self, key, after, limit):
        with self.store.connect(read_only=True) as db:
            db.execute("BEGIN")
            finding = self.finding_row(db, key)
            rows = db.execute(
                """
                SELECT id, finding_version, action, note, effective_tier, created_at, snapshot FROM finding_reviews
                WHERE finding_id=? AND id>? ORDER BY id LIMIT ?
            """,
                (finding["id"], after, limit + 1),
            ).fetchall()
        return {
            "items": [
                {**dict(row), "snapshot": json.loads(row["snapshot"])}
                for row in rows[:limit]
            ],
            "next_after": rows[limit - 1]["id"] if len(rows) > limit else None,
        }
