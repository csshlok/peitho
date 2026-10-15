"""On-disk production-dimension exact versus compressed retrieval benchmark."""

import json
import os
import platform
from pathlib import Path
from time import perf_counter

import psutil
import pytest

from peitho.embeddings import DIMENSIONS
from peitho.enrichment import Enrichment
from peitho.retrieval import Retrieval, Scope
from peitho.store import Store


class BenchmarkModel:
    def __init__(self, queries):
        self.queries = queries

    def identity(self):
        return "benchmark-v1"

    def query(self, _key, text):
        return self.queries[int(text.split()[-1])]


def populate(store, posts, per_post, key, rng, np):
    for start in range(0, posts, 500):
        stop = min(start + 500, posts)
        passage_start, passage_stop = start * per_post + 1, stop * per_post + 1
        vectors = rng.standard_normal(
            (passage_stop - passage_start, DIMENSIONS), dtype=np.float32
        )
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        with store.connect() as db:
            # Only the generated fixture skips forced disk flushes. Production writes keep WAL durability.
            db.execute("PRAGMA synchronous=OFF")
            db.executemany(
                """INSERT INTO posts (id,public_id,creator,source_id,published_on,permalink,post_type)
                VALUES (?,?,?,?,?,'https://example.invalid/source','video')""",
                (
                    (
                        i,
                        f"post-{i}",
                        f"creator{i % 100:02d}",
                        str(i),
                        f"2025-01-{1 + i % 28:02d}",
                    )
                    for i in range(start + 1, stop + 1)
                ),
            )
            db.executemany(
                """INSERT INTO passages (id,public_id,post_id,source_kind,text,language)
                VALUES (?,?,?,'transcript','study archive material','pt')""",
                (
                    (i, f"ev-{i}", (i - 1) // per_post + 1)
                    for i in range(passage_start, passage_stop)
                ),
            )
            db.executemany(
                """INSERT INTO embedding_vectors (passage_id,model,window,start_char,end_char,vector)
                VALUES (?, ?, 0, 0, 22, ?)""",
                (
                    (i, key, vector.astype("<f4", copy=False).tobytes())
                    for i, vector in enumerate(vectors, passage_start)
                ),
            )
            db.execute("DELETE FROM embedding_pending")
    with store.connect() as db:
        db.execute(
            "INSERT INTO embedding_state VALUES (1,?,?)", (key, posts * per_post)
        )
        db.execute("ANALYZE")


@pytest.mark.archive_scale
@pytest.mark.skipif(
    os.getenv("PEITHO_RUN_VECTOR_SCALE") != "1", reason="large on-disk benchmark"
)
def test_vector_index_at_archive_scale(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("turbovec")
    posts = int(os.getenv("PEITHO_VECTOR_TEST_POSTS", "100000"))
    per_post = int(os.getenv("PEITHO_VECTOR_TEST_PASSAGES", "10"))
    rng = np.random.default_rng(871526)
    queries = rng.standard_normal((5, DIMENSIONS), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    store = Store(tmp_path / "scale.sqlite3")
    store.initialize()
    model = BenchmarkModel(queries)
    worker = Enrichment(store, model)
    retrieval = Retrieval(store, worker)
    start = perf_counter()
    populate(store, posts, per_post, model.identity(), rng, np)
    seed_time = perf_counter() - start
    start = perf_counter()
    generation = worker.vectors.build(model.identity(), force=True)
    build_time = perf_counter() - start
    assert generation["vectors"] == posts * per_post
    recall, exact_ms, compressed_ms, filtered_ms = [], [], [], []
    for i in range(len(queries)):
        query = f"study {i}"
        start = perf_counter()
        compressed = retrieval.find(query, mode="semantic")
        compressed_ms.append((perf_counter() - start) * 1000)
        start = perf_counter()
        exact = retrieval.find(query, mode="semantic", force_exact=True)
        exact_ms.append((perf_counter() - start) * 1000)
        truth = {row["post_id"] for row in exact}
        recall.append(len(truth & {row["post_id"] for row in compressed}) / len(truth))
        start = perf_counter()
        filtered = retrieval.find(
            query, mode="hybrid", scope=Scope(creator="creator01")
        )
        filtered_ms.append((perf_counter() - start) * 1000)
        assert len(filtered) == min(10, (posts + 99) // 100)
        assert {item["creator"] for item in filtered} == {"creator01"}
    print(
        json.dumps(
            {
                "posts": posts,
                "passages": posts * per_post,
                "archive_bytes": store.database.stat().st_size,
                "compressed_bytes": generation["bytes"],
                "seed_seconds": round(seed_time, 2),
                "build_seconds": round(build_time, 2),
                "recall_at_10": recall,
                "exact_ms": [round(t, 1) for t in exact_ms],
                "compressed_ms_cold_then_warm": [round(t, 1) for t in compressed_ms],
                "creator_hybrid_ms": [round(t, 1) for t in filtered_ms],
                "os": platform.platform(),
                "ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
                "cpu_logical": os.cpu_count(),
                "cpu": platform.processor(),
                "peak_working_set_bytes": getattr(
                    psutil.Process().memory_info(), "peak_wset", None
                ),
                "wal_bytes": Path(str(store.database) + "-wal").stat().st_size
                if Path(str(store.database) + "-wal").exists()
                else 0,
            }
        ),
        flush=True,
    )
    assert sum(recall) / len(recall) >= 0.95
