from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date

from .archive import EVIDENCE_FIELDS, search
from .embeddings import ModelUnavailable
from .enrichment import Enrichment
from .manifest import creator_handle
from .store import VISIBLE, Store
from .vectors import MATRIX_BATCH, matrix

JOIN = "JOIN passages p ON p.id=v.passage_id JOIN posts post ON post.id=p.post_id LEFT JOIN media ON media.id=p.media_id"
POST_SCAN = """
    FROM posts post CROSS JOIN passages p ON p.post_id=post.id
    CROSS JOIN embedding_vectors v ON v.passage_id=p.id
    LEFT JOIN media ON media.id=p.media_id
"""
TAG_FILTER = """
    post.id IN (
        SELECT post_id FROM tag_overrides WHERE tag_id=? AND label IS NOT NULL
        UNION
        SELECT a.post_id FROM automatic_tags a JOIN passages tp ON tp.id=a.passage_id
        LEFT JOIN media tm ON tm.id=tp.media_id
        WHERE a.tag_id=? AND (tp.media_id IS NULL OR tm.status IN ('transcribed','recognized'))
        AND NOT EXISTS (SELECT 1 FROM tag_overrides o WHERE o.post_id=a.post_id AND o.tag_id=a.tag_id)
    )
"""


@dataclass(frozen=True)
class Scope:
    creator: str | None = None
    source_kind: str | None = None
    tag: str | None = None
    start: date | None = None
    end: date | None = None
    post_type: str | None = None
    language: str | None = None

    def filters(self) -> tuple[str, list]:
        if self.start and self.end and self.start > self.end:
            raise ValueError("start date must be on or before end date")
        if self.source_kind not in {None, "caption", "transcript", "ocr", "disclosure"}:
            raise ValueError("invalid source kind")
        if self.post_type not in {None, "text", "image", "video", "reel", "carousel"}:
            raise ValueError("invalid post type")
        if self.language is not None and not re.fullmatch(
            r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*", self.language
        ):
            raise ValueError("language must be an ISO language code")
        clauses = [VISIBLE]
        params = []
        for clause, value in (
            (
                "post.creator=?",
                creator_handle(self.creator) if self.creator is not None else None,
            ),
            ("p.source_kind=?", self.source_kind),
            ("post.published_on>=?", self.start.isoformat() if self.start else None),
            ("post.published_on<=?", self.end.isoformat() if self.end else None),
            ("post.post_type=?", self.post_type),
            ("p.language=? COLLATE NOCASE", self.language),
        ):
            if value is not None:
                clauses.append(clause)
                params.append(value)
        if self.tag is not None:
            if not re.fullmatch(
                r"(?:topic|hashtag|account|custom):[\w.\-]{1,128}", self.tag
            ):
                raise ValueError("tag must be a normalized tag ID")
            clauses.append(TAG_FILTER)
            params.extend([self.tag] * 2)
        return " AND ".join(clauses), params


class Retrieval:
    def __init__(self, store: Store, enrichment: Enrichment | None = None):
        self.store = store
        self.enrichment = enrichment if enrichment is not None else Enrichment(store)

    def find(
        self,
        query: str,
        *,
        limit: int = 10,
        mode: str = "keyword",
        scope: Scope = Scope(),
        force_exact: bool = False,
    ) -> list[dict]:
        query = unicodedata.normalize("NFC", query.strip())
        if len(query) > 500 or not 1 <= limit <= 100:
            raise ValueError("search accepts at most 500 characters and 1–100 results")
        if mode not in {"keyword", "semantic", "hybrid"}:
            raise ValueError("invalid search mode")
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query)))
        if not terms and (query or not scope.tag):
            raise ValueError("enter searchable words or select a tag")
        where, params = scope.filters()
        grouped = mode != "keyword" or not query
        if mode == "keyword" and not any(
            (scope.tag, scope.start, scope.end, scope.post_type, scope.language)
        ):
            # Preserve the existing keyword response and its support for prototype archives.
            return search(
                self.store.database, query, scope.creator, limit, scope.source_kind
            )
        if not self.store.database.is_file():
            raise ValueError("archive is missing. Import a manifest first")

        model_key = query_vector = None
        if query and mode != "keyword":
            try:
                model_key = self.enrichment.model.identity()
                query_vector = self.enrichment.model.query(model_key, query)
            except ModelUnavailable:
                if mode == "semantic":
                    raise

        with self.store.connect(read_only=True) as db:
            db.execute("BEGIN")
            if db.execute("PRAGMA user_version").fetchone()[0] < 2:
                if mode == "hybrid" and not any(
                    (scope.tag, scope.start, scope.end, scope.post_type, scope.language)
                ):
                    return search(
                        self.store.database,
                        query,
                        scope.creator,
                        limit,
                        scope.source_kind,
                    )
                raise ValueError(
                    "Open the sidecar or import again to upgrade this archive for filtered retrieval"
                )
            if not terms:
                return self.tagged_posts(db, where, params, limit)
            maximum = min(400, limit * 4) if grouped else limit
            keyword = (
                self.lexical(db, terms, where, params, maximum, grouped)
                if mode != "semantic"
                else []
            )
            semantic = []
            if model_key is not None and query_vector is not None:
                semantic = self.semantic(
                    db,
                    model_key,
                    query_vector,
                    where,
                    params,
                    maximum,
                    limit,
                    force_exact or bool(params),
                    any((scope.creator, scope.start, scope.end, scope.tag)),
                )
            if mode == "semantic":
                return semantic[:limit]
            return self.combine(keyword, semantic)[:limit] if grouped else keyword

    @staticmethod
    def lexical(db, terms, where, params, limit, grouped):
        match = " AND ".join(f'"{term}"' for term in terms)
        cursor = db.execute(
            f"""
            SELECT {EVIDENCE_FIELDS} FROM passage_search JOIN passages p ON p.id=passage_search.rowid
            JOIN posts post ON post.id=p.post_id LEFT JOIN media ON media.id=p.media_id
            WHERE passage_search MATCH ? AND {where}
            ORDER BY passage_search.rank, post.published_on DESC, p.id
        """,
            (match, *params),
        )
        return collect(cursor, limit, grouped)

    @staticmethod
    def tagged_posts(db, where, params, limit):
        cursor = db.execute(
            f"""
            SELECT {EVIDENCE_FIELDS} FROM passages p JOIN posts post ON post.id=p.post_id
            LEFT JOIN media ON media.id=p.media_id WHERE {where} ORDER BY post.published_on DESC, p.id
        """,
            params,
        )
        return collect(cursor, limit, True)

    def semantic(
        self,
        db,
        key,
        vector,
        where,
        params,
        limit,
        requested,
        force_exact,
        post_scoped,
    ):
        source = f"FROM embedding_vectors v {JOIN} WHERE v.model=? AND {where}"
        parameters = (key, *params)
        candidates = (
            None
            if force_exact
            else self.enrichment.vectors.candidates(
                db, key, vector, max(128, limit * 12)
            )
        )
        if candidates:
            ids, through = candidates
            winners = {}
            for start in range(0, len(ids), MATRIX_BATCH):
                batch = ids[start : start + MATRIX_BATCH]
                placeholders = ",".join("?" for _ in batch)
                rows = db.execute(
                    f"SELECT v.id, p.post_id, v.vector {source} AND v.id IN ({placeholders})",
                    (*parameters, *batch),
                ).fetchall()
                reduce_vectors(winners, rows, vector, limit)
            self.scan_vectors(
                db,
                winners,
                vector,
                limit,
                source + " AND v.id>?",
                (*parameters, through),
            )
            # Heavy tombstoning or duplicate passages can exhaust the compressed shortlist.
            if len(winners) < requested:
                self.scan_vectors(db, winners, vector, limit, source, parameters)
        else:
            winners = {}
            scan = f"{POST_SCAN} WHERE v.model=? AND {where}" if post_scoped else source
            self.scan_vectors(db, winners, vector, limit, scan, parameters)
        ordered = sorted(winners.values(), reverse=True)
        if not ordered:
            return []
        ids = [-winner[1] for winner in ordered]
        placeholders = ",".join("?" for _ in ids)
        results = {}
        for row in db.execute(
            f"""SELECT v.id AS vector_id, v.start_char, v.end_char, {EVIDENCE_FIELDS}
                {source} AND v.id IN ({placeholders})""",
            (*parameters, *ids),
        ):
            evidence = dict(row)
            identifier = evidence.pop("vector_id")
            start, end = evidence.pop("start_char"), evidence.pop("end_char")
            evidence["matched_span"] = {"start_char": start, "end_char": end}
            results[identifier] = evidence
        return [results[identifier] for identifier in ids if identifier in results]

    @staticmethod
    def scan_vectors(db, winners, vector, limit, source, parameters):
        cursor = db.execute(f"SELECT v.id, p.post_id, v.vector {source}", parameters)
        while rows := cursor.fetchmany(MATRIX_BATCH):
            reduce_vectors(winners, rows, vector, limit)

    @staticmethod
    def combine(keyword, semantic):
        scores = {}
        passages = {}
        for weight, rows in ((1.2, keyword), (1.0, semantic)):
            for rank, row in enumerate(rows, 1):
                key = row["post_id"]
                passages.setdefault(key, row)
                scores[key] = scores.get(key, 0.0) + weight / (60 + rank)
        return [
            passages[key] for key in sorted(scores, key=lambda key: (-scores[key], key))
        ]


def collect(cursor, limit, grouped):
    hits = []
    seen = set()
    for row in cursor:
        if grouped and row["post_id"] in seen:
            continue
        seen.add(row["post_id"])
        hits.append(dict(row))
        if len(hits) == limit:
            break
    return hits


def reduce_vectors(winners, rows, vector, limit):
    if not rows:
        return
    scores = matrix(rows) @ vector
    for row, score in zip(rows, scores, strict=True):
        key = row["post_id"]
        candidate = (float(score), -row["id"])
        if key not in winners or candidate > winners[key]:
            winners[key] = candidate
    if len(winners) > limit:
        keep = set(sorted(winners, key=winners.get, reverse=True)[:limit])
        for key in winners.keys() - keep:
            del winners[key]
