import json
import logging
import re
from threading import Event
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, StringConstraints, model_validator

from .detection import normalized
from .manifest import source_text
from .store import Store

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
