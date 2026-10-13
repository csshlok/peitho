from __future__ import annotations

import logging
import sqlite3
import time
from threading import Event, Thread

from .embeddings import EmbeddingModel, ModelUnavailable
from .store import Store
from .tags import tag_batch
from .vectors import VectorIndex

LOG = logging.getLogger(__name__)
EMBED_BATCH = 12
ENROLL_BATCH = 512


class Enrichment:
    def __init__(self, store: Store, model=None):
        self.store = store
        self.model = (
            model
            if model is not None
            else EmbeddingModel(store.database.parent / "models")
        )
        self.vectors = VectorIndex(store)
        self.stopping = Event()
        self.thread: Thread | None = None
        self.model_error: str | None = None

    def start(self) -> None:
        self.vectors.recover()
        self.thread = Thread(target=self.run, name="peitho-enrichment", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stopping.set()
        if self.thread:
            self.thread.join()

    def run(self) -> None:
        model_check = vector_check = 0.0
        key = None
        while not self.stopping.is_set():
            try:
                tagged = tag_batch(self.store)
                moment = time.monotonic()
                if moment >= model_check:
                    try:
                        key = self.model.identity()
                        self.model_error = None
                    except ModelUnavailable as error:
                        key, self.model_error = None, str(error)
                    model_check = moment + 2
                if key:
                    try:
                        if self.embed_batch(key):
                            continue
                    except ModelUnavailable as error:
                        key, self.model_error = None, str(error)
                    if key and moment >= vector_check:
                        vector_check = moment + 20
                        self.vectors.build(key, interrupted=self.stopping.is_set)
                        self.prune(key)
                if tagged:
                    continue
            except (sqlite3.Error, OSError, RuntimeError, ValueError):
                LOG.warning(
                    "Derived indexing will retry after a local storage or model error."
                )
            self.stopping.wait(0.2)

    def enroll(self, key: str) -> None:
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO embedding_models VALUES (?)", (key,))
            db.execute(
                """
                INSERT INTO embedding_state (slot, model) VALUES (1,?)
                ON CONFLICT(slot) DO UPDATE SET model=excluded.model, enrolled_through=0 WHERE model<>excluded.model
            """,
                (key,),
            )
            point = db.execute(
                "SELECT enrolled_through FROM embedding_state WHERE slot=1"
            ).fetchone()[0]
            ids = db.execute(
                "SELECT id FROM passages WHERE id>? ORDER BY id LIMIT ?",
                (point, ENROLL_BATCH),
            ).fetchall()
            if ids:
                db.execute(
                    """
                    INSERT OR IGNORE INTO embedding_pending (passage_id) SELECT p.id FROM passages p
                    WHERE p.id>? AND p.id<=? AND NOT EXISTS (
                        SELECT 1 FROM embedding_vectors v WHERE v.passage_id=p.id AND v.model=?
                    )
                """,
                    (point, ids[-1][0], key),
                )
                db.execute(
                    "UPDATE embedding_state SET enrolled_through=? WHERE slot=1",
                    (ids[-1][0],),
                )

    def pending(self, key: str):
        while not self.stopping.is_set():
            with self.store.connect(read_only=True) as db:
                db.execute("BEGIN")
                state = db.execute(
                    "SELECT * FROM embedding_state WHERE slot=1"
                ).fetchone()
                maximum = db.execute("SELECT MAX(id) FROM passages").fetchone()[0] or 0
                queued = db.execute(
                    """
                    SELECT p.id, p.public_id, p.text, q.next_window, q.model FROM embedding_pending q
                    JOIN passages p ON p.id=q.passage_id ORDER BY q.passage_id LIMIT ?
                    """,
                    (EMBED_BATCH,),
                ).fetchall()
            if state and state["model"] == key:
                through = state["enrolled_through"]
                if through >= maximum or (queued and queued[0]["id"] <= through):
                    return queued
            # Find the next historical batch even when newer imports already queued work.
            self.enroll(key)
        return []

    def embed_batch(self, key: str) -> int:
        work = []
        windows = []
        for row in self.pending(key):
            start = row["next_window"] if row["model"] == key else 0
            all_windows = self.model.windows(key, row["text"])
            end = min(len(all_windows), start + EMBED_BATCH - len(windows))
            part = all_windows[start:end]
            work.append((row, start, end, end >= len(all_windows), part))
            windows.extend(part)
            if len(windows) == EMBED_BATCH:
                break
        if not work:
            return 0
        vectors = iter(self.model.encode(key, windows) if windows else ())
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if self.stopping.is_set():
                return 0
            for row, start, end, complete, part in work:
                values = [
                    (
                        row["id"],
                        key,
                        index,
                        window.start,
                        window.end,
                        next(vectors).tobytes(),
                    )
                    for index, window in enumerate(part, start)
                ]
                active = db.execute(
                    """
                    SELECT 1 FROM embedding_pending q JOIN passages p ON p.id=q.passage_id
                    WHERE q.passage_id=? AND p.public_id=? AND q.next_window=? AND q.model IS ?
                """,
                    (row["id"], row["public_id"], row["next_window"], row["model"]),
                ).fetchone()
                if not active:
                    continue
                db.executemany(
                    """
                    INSERT INTO embedding_vectors (passage_id, model, window, start_char, end_char, vector)
                    VALUES (?,?,?,?,?,?) ON CONFLICT(passage_id, model, window) DO NOTHING
                """,
                    values,
                )
                if complete:
                    db.execute(
                        "DELETE FROM embedding_pending WHERE passage_id=?", (row["id"],)
                    )
                else:
                    db.execute(
                        "UPDATE embedding_pending SET next_window=?, model=? WHERE passage_id=?",
                        (end, key, row["id"]),
                    )
        return len(work)

    def status(self) -> dict:
        try:
            key = self.model.identity()
        except ModelUnavailable as error:
            key, detail = None, str(error)
        else:
            detail = self.model_error
        with self.store.connect(read_only=True) as db:
            db.execute("BEGIN")
            pending_tags = db.execute(
                "SELECT COUNT(*) FROM post_tag_state WHERE tagged_revision<revision"
            ).fetchone()[0]
            state = db.execute(
                "SELECT * FROM embedding_state WHERE slot=1 AND model=?", (key,)
            ).fetchone()
            cursor = state["enrolled_through"] if state else 0
            pending_vectors = db.execute(
                """
                SELECT (SELECT COUNT(*) FROM embedding_pending)
                     + (SELECT COUNT(*) FROM passages p WHERE p.id>?
                        AND NOT EXISTS (SELECT 1 FROM embedding_pending q WHERE q.passage_id=p.id)
                        AND NOT EXISTS (SELECT 1 FROM embedding_vectors v WHERE v.passage_id=p.id AND v.model=?))
            """,
                (cursor, key),
            ).fetchone()[0]
            count = db.execute(
                "SELECT COUNT(*) FROM embedding_vectors WHERE model=?", (key,)
            ).fetchone()[0]
            generation = db.execute(
                "SELECT vectors FROM vector_generations WHERE model=? AND slot=1",
                (key,),
            ).fetchone()
        return {
            "available": key is not None and detail is None,
            "message": detail,
            "tags_pending": pending_tags,
            "passages_pending": pending_vectors,
            "vectors": count,
            "compressed_vectors": generation[0] if generation else 0,
        }

    def prune(self, key: str) -> int:
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                """
                SELECT model FROM embedding_models WHERE model<>?
                AND model NOT IN (SELECT model FROM vector_generations) LIMIT 1
            """,
                (key,),
            ).fetchone()
            if previous is None:
                return 0
            stale = previous["model"]
            count = db.execute(
                """
                DELETE FROM embedding_vectors WHERE id IN (
                    SELECT id FROM embedding_vectors WHERE model=? LIMIT ?
                )
            """,
                (stale, ENROLL_BATCH),
            ).rowcount
            if count < ENROLL_BATCH:
                db.execute("DELETE FROM embedding_models WHERE model=?", (stale,))
            return count
