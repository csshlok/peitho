from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

from .retrieval_schema import RETRIEVAL_SCHEMA
from .review_schema import REVIEW_SCHEMA

SCHEMA_VERSION = 4


def visible_media(alias: str) -> str:
    """Committed text stays visible while a reimport is pending, blocked, or cancelled."""
    done = "('transcribed','recognized')"
    return (
        f"({alias}.status IN {done} OR ({alias}.status IN ('pending','blocked','cancelled')"
        f" AND {alias}.output_status IN {done}))"
    )


VISIBLE = f"(p.media_id IS NULL OR {visible_media('media')})"
INSTAGRAM_SCHEMA = """
CREATE TABLE instagram_imports (
    job_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    post_limit INTEGER NOT NULL CHECK (post_limit BETWEEN 1 AND 30),
    download_media INTEGER NOT NULL CHECK (download_media IN (0,1)),
    coverage TEXT
);
"""
SCHEMA = """
CREATE TABLE posts (
    id INTEGER PRIMARY KEY,
    public_id TEXT NOT NULL UNIQUE,
    creator TEXT NOT NULL,
    source_id TEXT NOT NULL,
    published_on TEXT NOT NULL,
    permalink TEXT NOT NULL,
    post_type TEXT,
    text_digest TEXT,
    UNIQUE (creator, source_id)
);
CREATE INDEX posts_creator_date ON posts (creator, published_on, id);

CREATE TABLE jobs (
    id TEXT NOT NULL UNIQUE,
    manifest TEXT NOT NULL,
    creator TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    stage TEXT NOT NULL DEFAULT 'validate',
    requested_action TEXT,
    byte_offset INTEGER NOT NULL DEFAULT 0,
    total_posts INTEGER NOT NULL DEFAULT 0,
    published_posts INTEGER NOT NULL DEFAULT 0,
    media_summary TEXT,
    error_code TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX jobs_status ON jobs (status);
CREATE INDEX jobs_creator_status ON jobs (creator, status);
CREATE TABLE staged_posts (
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    source_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (job_id, ordinal),
    UNIQUE (job_id, source_id)
);

CREATE TABLE media (
    id INTEGER PRIMARY KEY,
    post_id INTEGER NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    slot TEXT NOT NULL,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    path TEXT,
    kind TEXT NOT NULL,
    slide INTEGER,
    status TEXT NOT NULL DEFAULT 'pending',
    output_status TEXT,
    error_code TEXT,
    error TEXT,
    digest TEXT,
    engine TEXT,
    duration_ms INTEGER,
    language TEXT,
    confidence REAL,
    UNIQUE (post_id, slot)
);
CREATE INDEX media_job_status ON media(job_id, status, id);

CREATE TABLE passages (
    id INTEGER PRIMARY KEY,
    public_id TEXT NOT NULL UNIQUE,
    post_id INTEGER NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    media_id INTEGER REFERENCES media(id) ON DELETE CASCADE,
    source_kind TEXT NOT NULL,
    text TEXT NOT NULL,
    start_ms INTEGER,
    end_ms INTEGER,
    slide INTEGER,
    language TEXT,
    confidence REAL
);
CREATE INDEX passages_post ON passages(post_id);
CREATE INDEX passages_media ON passages(media_id);
CREATE VIRTUAL TABLE passage_search USING fts5(
    text, content='passages', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER passages_insert AFTER INSERT ON passages BEGIN
    INSERT INTO passage_search(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER passages_delete AFTER DELETE ON passages BEGIN
    INSERT INTO passage_search(passage_search, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""


@dataclass(frozen=True)
class Passage:
    source_kind: str
    text: str
    start_ms: int | None = None
    end_ms: int | None = None
    slide: int | None = None
    language: str | None = None
    confidence: float | None = None


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def fingerprint(*values: object) -> str:
    data = json.dumps(values, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def post_identity(creator: str, source_id: str) -> str:
    return "post_" + fingerprint(creator, source_id)


def add_passages(
    connection, post_id: int, post_key: str, source: str, passages, media_id=None
):
    connection.executemany(
        """
        INSERT INTO passages (public_id, post_id, media_id, source_kind, text, start_ms,
                              end_ms, slide, language, confidence)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (
            (
                "ev_"
                + fingerprint(
                    post_key,
                    "paid-partnership"
                    if passage.source_kind == "disclosure"
                    else source,
                    index,
                    passage.text,
                    passage.start_ms,
                    passage.end_ms,
                    passage.slide,
                ),
                post_id,
                media_id,
                passage.source_kind,
                passage.text,
                passage.start_ms,
                passage.end_ms,
                passage.slide,
                passage.language,
                passage.confidence,
            )
            for index, passage in enumerate(passages)
        ),
    )


def media_slot(item, index: int) -> str:
    if item.slide is not None:
        return f"{item.kind}:slide:{item.slide}"
    return f"{item.kind}:item:{index}"


def prepared_passages(post) -> list[Passage]:
    passages = [Passage("caption", post.caption)] if post.caption else []
    passages.extend(
        Passage(
            "transcript",
            segment.text,
            segment.start_ms,
            segment.end_ms,
            language=segment.language,
        )
        for segment in post.transcript
    )
    if post.paid_partnership:
        label = "Paid partnership"
        if isinstance(post.paid_partnership, str):
            label += f" with {post.paid_partnership}"
        passages.append(Passage("disclosure", label))
    return passages


def prepared_digest(passages: list[Passage]) -> str:
    return fingerprint(*(list(vars(passage).values()) for passage in passages))


class Store:
    def __init__(self, database: Path):
        self.database = database.resolve()
        self.work = self.database.with_name(f"{self.database.name}.work")
        self.write_lock = Lock()

    @contextmanager
    def connect(self, *, read_only: bool = False):
        address = (
            self.database.as_uri() + "?mode=ro" if read_only else str(self.database)
        )
        # Serialize writes and their automatic WAL checkpoints, including API actions.
        with nullcontext() if read_only else self.write_lock:
            connection = sqlite3.connect(address, uri=read_only, timeout=10)
            try:
                connection.row_factory = sqlite3.Row
                connection.execute("PRAGMA foreign_keys=ON")
                with connection:
                    yield connection
            finally:
                connection.close()

    def initialize(self) -> None:
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.work.mkdir(exist_ok=True)
        with self.connect() as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise ValueError(
                    f"archive schema {version} is newer than this version of Peitho"
                )
            connection.execute("PRAGMA journal_mode=WAL")
            if version == SCHEMA_VERSION:
                return
            names = {
                row[0] for row in connection.execute("SELECT name FROM sqlite_master")
            }
            legacy = {"posts", "evidence"} <= names
            if legacy or version:
                self.backup(connection, version)
            schema = ["BEGIN IMMEDIATE;"]
            if version == 0:
                if legacy:
                    schema.append("ALTER TABLE posts RENAME TO legacy_posts;")
                schema.append(SCHEMA)
            if version < 2:
                schema.append(RETRIEVAL_SCHEMA)
            if version < 3:
                schema.append(REVIEW_SCHEMA)
            schema.append(INSTAGRAM_SCHEMA)
            connection.executescript("\n".join(schema))
            if legacy:
                self.migrate_legacy(connection)
            connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def backup(self, connection, version: int) -> None:
        prefix = f"{self.database.name}.v{version}-{uuid4().hex[:8]}.bak"
        target = self.database.with_name(prefix)
        pending = target.with_suffix(".part")
        destination = sqlite3.connect(pending)
        try:
            connection.backup(destination, pages=256)
            if destination.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("could not verify the prototype archive backup")
        finally:
            destination.close()
        pending.replace(target)

    @staticmethod
    def migrate_legacy(connection) -> None:
        for post in connection.execute("SELECT * FROM legacy_posts ORDER BY id"):
            post_key = post_identity(post["creator"], post["source_id"])
            connection.execute(
                """
                INSERT INTO posts (id, public_id, creator, source_id, published_on, permalink)
                VALUES (?, ?, ?, ?, ?, ?)
            """,
                (
                    post["id"],
                    post_key,
                    post["creator"],
                    post["source_id"],
                    post["published_on"],
                    post["permalink"],
                ),
            )
        # Read the old FTS table once. Its unindexed post_id would make per-post lookups quadratic.
        for row in connection.execute("""
            SELECT e.post_id, p.public_id, e.text, e.start_ms,
                   ROW_NUMBER() OVER (PARTITION BY e.post_id ORDER BY e.rowid) - 1 AS ordinal
            FROM evidence e JOIN posts p ON p.id = e.post_id ORDER BY e.post_id, e.rowid
        """):
            source_kind = "caption" if row["start_ms"] is None else "transcript"
            identity = "ev_" + fingerprint(
                row["public_id"],
                "prepared",
                row["ordinal"],
                row["text"],
                row["start_ms"],
                None,
                None,
            )
            connection.execute(
                """
                INSERT INTO passages (public_id, post_id, source_kind, text, start_ms) VALUES (?, ?, ?, ?, ?)
            """,
                (identity, row["post_id"], source_kind, row["text"], row["start_ms"]),
            )
        connection.execute("DROP TABLE evidence")
        connection.execute("DROP TABLE legacy_posts")

    def publish_post(
        self, connection, job_id: str, creator: str, post, unchanged=frozenset()
    ) -> None:
        key = post_identity(creator, post.id)
        prepared = prepared_passages(post)
        digest = prepared_digest(prepared)
        existing = connection.execute(
            "SELECT id, text_digest FROM posts WHERE public_id=?", (key,)
        ).fetchone()
        row = connection.execute(
            """
            INSERT INTO posts (public_id, creator, source_id, published_on, permalink, post_type, text_digest)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(public_id) DO UPDATE SET published_on=excluded.published_on,
                permalink=excluded.permalink, post_type=excluded.post_type, text_digest=excluded.text_digest
            RETURNING id
        """,
            (
                key,
                creator,
                post.id,
                post.published_on.isoformat(),
                post.permalink,
                post.post_type,
                digest,
            ),
        ).fetchone()
        post_id = row["id"]
        if existing is None or existing["text_digest"] != digest:
            connection.execute(
                "DELETE FROM passages WHERE post_id=? AND media_id IS NULL", (post_id,)
            )
            add_passages(connection, post_id, key, "prepared", prepared)

        for index, item in enumerate(post.media, 1):
            slot = media_slot(item, index)
            if (key, slot) not in unchanged:
                # Replaced or missing bytes: hide the old text until it is extracted again.
                connection.execute(
                    "UPDATE media SET digest=NULL, output_status=NULL WHERE post_id=? AND slot=?",
                    (post_id, slot),
                )
            connection.execute(
                """
                INSERT INTO media (post_id, slot, job_id, path, kind, slide) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(post_id, slot) DO UPDATE SET job_id=excluded.job_id, path=excluded.path,
                    slide=excluded.slide, status='pending', error_code=NULL, error=NULL
            """,
                (post_id, slot, job_id, item.path, item.kind, item.slide),
            )
        connection.execute(
            "DELETE FROM media WHERE post_id=? AND job_id<>?", (post_id, job_id)
        )
