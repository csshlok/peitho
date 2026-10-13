from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from .manifest import creator_handle
from .store import Store

EVIDENCE_FIELDS = """
    p.public_id AS evidence_id, post.public_id AS post_id, post.source_id,
    post.creator, post.published_on, post.permalink, post.post_type, p.source_kind,
    p.text, p.start_ms, p.end_ms, p.slide, p.language, p.confidence
"""
VISIBLE = "(p.media_id IS NULL OR media.status IN ('transcribed','recognized'))"


def import_manifest(database: Path, manifest: Path) -> tuple[str, int]:
    from .jobs import JobRunner, workspace_writer

    store = Store(database)
    with workspace_writer(store):
        store.initialize()
        runner = JobRunner(store)
        runner.recover()
        result = run_import(runner, runner.queue(manifest))
    if result["status"] != "completed":
        raise ValueError(
            result["error"] or f"Import ended in the {result['status']} state."
        )
    return result["creator"], result["published_posts"]


def run_import(runner, job_id: str) -> dict:
    result = runner.status(job_id)
    while result["status"] in {"queued", "running"}:
        if not runner.step():
            break
        result = runner.status(job_id)
    runner.cleanup()
    return result


def search(
    database: Path,
    query: str,
    creator: str | None,
    limit: int,
    source_kind: str | None = None,
) -> list[dict]:
    query = unicodedata.normalize("NFC", query)
    if len(query) > 500:
        raise ValueError("search must contain at most 500 characters")
    terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query)))
    if not terms:
        raise ValueError("enter a search containing at least one letter or number")
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    if not database.is_file():
        raise ValueError("archive is missing. Import a manifest first")
    match = " AND ".join(f'"{term}"' for term in terms)
    store = Store(database)
    filters = ["passage_search MATCH ?", VISIBLE]
    parameters = [match]
    if creator is not None:
        filters.append("post.creator=?")
        parameters.append(creator_handle(creator))
    if source_kind is not None:
        filters.append("p.source_kind=?")
        parameters.append(source_kind)
    where = " AND ".join(filters)
    with store.connect(read_only=True) as connection:
        connection.execute("BEGIN")
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version:
            return [
                dict(row)
                for row in connection.execute(
                    f"""
                SELECT {EVIDENCE_FIELDS}
                FROM passage_search JOIN passages p ON p.id=passage_search.rowid
                JOIN posts post ON post.id=p.post_id LEFT JOIN media ON media.id=p.media_id
                WHERE {where} ORDER BY passage_search.rank, post.published_on DESC, p.id LIMIT ?
            """,
                    (*parameters, limit),
                )
            ]
        # A read of a prototype archive can still run before its first writer upgrades it.
        if source_kind == "ocr":
            return []
        return search_legacy(connection, match, creator, source_kind, limit)


def search_legacy(
    connection, match: str, creator: str | None, source_kind: str | None, limit: int
):
    creator = creator_handle(creator) if creator is not None else None
    timed = None if source_kind is None else int(source_kind == "transcript")
    return [
        dict(row)
        for row in connection.execute(
            """
        SELECT posts.creator, posts.published_on, posts.permalink, evidence.text, evidence.start_ms,
               CASE WHEN start_ms IS NULL THEN 'caption' ELSE 'transcript' END AS source_kind,
               NULL AS slide, NULL AS end_ms
        FROM evidence JOIN posts ON posts.id=evidence.post_id
        WHERE evidence MATCH ? AND (? IS NULL OR posts.creator=?)
          AND (? IS NULL OR (start_ms IS NOT NULL)=?)
        ORDER BY evidence.rank, posts.published_on DESC, evidence.rowid LIMIT ?
    """,
            (match, creator, creator, timed, timed, limit),
        )
    ]


def resolve_evidence(store: Store, evidence_id: str) -> dict:
    with store.connect(read_only=True) as connection:
        row = connection.execute(
            f"""
            SELECT {EVIDENCE_FIELDS} FROM passages p JOIN posts post ON post.id=p.post_id
            LEFT JOIN media ON media.id=p.media_id WHERE p.public_id=? AND {VISIBLE}
        """,
            (evidence_id,),
        ).fetchone()
    if row is None:
        raise LookupError("Evidence could not be found in the active archive.")
    return dict(row)


def creators(store: Store, after: str, limit: int) -> list[dict]:
    with store.connect(read_only=True) as connection:
        connection.execute("BEGIN")
        rows = connection.execute(
            """
            SELECT creator, COUNT(*) AS posts, MIN(published_on) AS first_post, MAX(published_on) AS last_post
            FROM posts WHERE creator>? GROUP BY creator ORDER BY creator LIMIT ?
        """,
            (after, limit),
        ).fetchall()
        counts = connection.execute(
            """
            SELECT p.creator, m.kind, m.status, COUNT(*) AS count FROM posts p JOIN media m ON p.id=m.post_id
            WHERE p.creator IN (SELECT DISTINCT creator FROM posts WHERE creator>? ORDER BY creator LIMIT ?)
            GROUP BY p.creator, m.kind, m.status
        """,
            (after, limit),
        ).fetchall()
    pages = {row["creator"]: {**dict(row), "media": {}} for row in rows}
    for row in counts:
        pages[row["creator"]]["media"].setdefault(row["kind"], {})[row["status"]] = row[
            "count"
        ]
    return list(pages.values())
