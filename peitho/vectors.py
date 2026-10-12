from __future__ import annotations

import logging
import re
from threading import Lock
from uuid import uuid4

from .embeddings import DIMENSIONS
from .media import revision
from .store import Store

LOG = logging.getLogger(__name__)
MATRIX_BATCH = 1024
MIN_COMPRESSED_VECTORS = 10_000
INDEX_NAME = re.compile(r"vectors-[0-9a-f]{32}\.tvim")


def matrix(rows):
    import numpy as np

    return np.frombuffer(b"".join(row["vector"] for row in rows), dtype="<f4").reshape(
        -1, DIMENSIONS
    )


def compressed_runtime():
    try:
        from turbovec import IdMapIndex
    except (ImportError, OSError):
        return None
    return IdMapIndex


class VectorIndex:
    def __init__(self, store: Store):
        self.store = store
        self.lock = Lock()
        self.cached_name: str | None = None
        self.cached = None
        self.failed: set[str] = set()

    def recover(self) -> None:
        # Derived files are owned by this workspace. The previous verified generation is retained.
        with self.store.connect(read_only=True) as db:
            retained = {
                row[0] for row in db.execute("SELECT name FROM vector_generations")
            }
        for path in self.store.work.glob("vectors-*.tvim"):
            if INDEX_NAME.fullmatch(path.name) and path.name not in retained:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    LOG.debug("Deferred cleanup of a vector generation still in use.")

    def build(
        self, key: str, *, force: bool = False, interrupted=lambda: False
    ) -> dict | None:
        runtime = compressed_runtime()
        if runtime is None:
            return None
        import numpy as np

        with self.store.connect(read_only=True) as db:
            row = db.execute(
                "SELECT MAX(id) AS last, COUNT(*) AS count FROM embedding_vectors WHERE model=?",
                (key,),
            ).fetchone()
            active = db.execute(
                "SELECT * FROM vector_generations WHERE slot=1"
            ).fetchone()
        if not row["count"] or (not force and row["count"] < MIN_COMPRESSED_VECTORS):
            return None
        through = row["last"]
        active_valid = (
            active is not None
            and active["name"] not in self.failed
            and self.matches_file(active)
        )
        if (
            not force
            and active_valid
            and active["model"] == key
            and through - active["through_id"]
            < max(1024, round(active["vectors"] * 0.1))
            and row["count"] >= active["vectors"] * 0.85
        ):
            return None

        index = runtime(dim=DIMENSIONS, bit_width=4)
        cursor = 0
        while cursor < through and not interrupted():
            with self.store.connect(read_only=True) as db:
                batch = db.execute(
                    """
                    SELECT id, vector FROM embedding_vectors WHERE model=? AND id>? AND id<=? ORDER BY id LIMIT ?
                """,
                    (key, cursor, through, MATRIX_BATCH),
                ).fetchall()
            if not batch:
                break
            index.add_with_ids(
                matrix(batch),
                np.asarray([item["id"] for item in batch], dtype=np.uint64),
            )
            cursor = batch[-1]["id"]
        if interrupted() or not len(index):
            return None
        name = f"vectors-{uuid4().hex}.tvim"
        path = self.store.work / name
        index.prepare()
        index.write(str(path))
        digest = revision(path)
        verified = runtime.load(str(path))
        try:
            if len(verified) != len(index):
                raise ValueError("Vector generation did not verify")
        finally:
            del verified
        result = {
            "name": name,
            "model": key,
            "through_id": through,
            "vectors": len(index),
            "bytes": path.stat().st_size,
        }
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            state = db.execute(
                "SELECT model FROM embedding_state WHERE slot=1"
            ).fetchone()
            if state and state[0] == key and not interrupted():
                if active_valid:
                    db.execute("DELETE FROM vector_generations WHERE slot=2")
                    db.execute("UPDATE vector_generations SET slot=2 WHERE slot=1")
                else:
                    db.execute("DELETE FROM vector_generations WHERE slot=1")
                db.execute(
                    "INSERT INTO vector_generations VALUES (1,?,?,?,?,?)",
                    (name, key, through, len(index), digest),
                )
            else:
                result = None
        self.recover()
        return result

    def matches_file(self, generation) -> bool:
        name = generation["name"]
        try:
            return (
                bool(INDEX_NAME.fullmatch(name))
                and revision(self.store.work / name) == generation["digest"]
            )
        except OSError:
            return False
