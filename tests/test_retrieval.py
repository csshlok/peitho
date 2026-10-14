import sqlite3
import subprocess
import sys
import time
from threading import Event

import pytest
from test_backend import (
    ControlledMedia,
    client_for,
    post,
    queue,
    wait_job,
    write_bundle,
)

from peitho.embeddings import DIMENSIONS, ModelUnavailable, Window
from peitho.enrichment import EMBED_BATCH, Enrichment
from peitho.jobs import JobRunner
from peitho.retrieval import Retrieval, Scope
from peitho.store import SCHEMA, Passage, Store, add_passages, post_identity
from peitho.tags import MAX_EVIDENCE, MAX_TAGS, read_tags, tag_batch


def wait_for(client, predicate):
    until = time.monotonic() + 25
    while time.monotonic() < until:
        result = client.get("/v1/retrieval/status")
        assert result.status_code == 200, result.text
        if predicate(result.json()):
            return result.json()
        time.sleep(0.05)
    pytest.fail(f"Indexing did not reach the expected state: {result.text}")


def transcript(text, start=1200, language="pt"):
    return {
        "text": text,
        "start_ms": start,
        "end_ms": start + 750,
        "language": language,
    }


def insert_post(db, handle, source, passages):
    key = post_identity(handle, source)
    row = db.execute(
        """
        INSERT INTO posts(public_id,creator,source_id,published_on,permalink)
        VALUES (?,?,?,'2025-01-01','https://example.invalid/source')
    """,
        (key, handle, source),
    ).lastrowid
    add_passages(db, row, key, "provided", passages)
    return key


class MissingModel:
    def identity(self):
        raise ModelUnavailable("Test model is missing.")


class FakeModel:
    """Deterministic index plumbing fixture, independent of actual E5 quality."""

    key = "fixture-v1"
    before_write = None

    def identity(self):
        return self.key

    def windows(self, _key, text):
        if not text.strip():
            return []
        if text.startswith("many "):
            return [Window((0,), pos, pos + 1) for pos in range(EMBED_BATCH + 3)]
        terms = text.casefold()
        bucket = (
            0
            if any(word in terms for word in ("zinc", "zinco", "sunscreen", "solar"))
            else 1
        )
        return [Window((bucket,), 0, len(text))]

    def encode(self, _key, windows):
        np = pytest.importorskip("numpy")
        rows = np.zeros((len(windows), DIMENSIONS), dtype="<f4")
        for row, window in zip(rows, windows, strict=True):
            row[window.tokens[0]] = 1
        if self.before_write:
            self.before_write()
        return rows

    def query(self, key, text):
        return self.encode(key, self.windows(key, text))[0]


def test_automatic_tags_citations_and_persistent_overrides(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    message = "✨ Protec\u0327a\u0303o solar, #Beleza e @Pele.Oficial."
    name = post_identity("demo_studio", "topic")
    with client_for(store, enrichment=Enrichment(store, MissingModel())) as client:
        original = post("topic", caption=message, post_type="carousel")
        manifest = write_bundle(tmp_path, [original, post("empty")])
        assert wait_job(client, queue(client, manifest))["status"] == "completed"
        wait_for(client, lambda value: value["tags_pending"] == 0)
        endpoint = f"/v1/posts/{name}/tags"
        baseline = client.get(endpoint).json()
        tags = {item["id"]: item for item in baseline["tags"]}
        assert set(tags) == {
            "topic:sunscreen",
            "hashtag:beleza",
            "account:pele.oficial",
        }
        assert baseline["status"] == "ready"
        evidence = tags["topic:sunscreen"]["evidence"][0]
        assert evidence["quote"] == "Protec\u0327a\u0303o solar"
        assert (
            message[evidence["start_char"] : evidence["end_char"]] == evidence["quote"]
        )
        assert (
            client.get(f"/v1/evidence/{evidence['evidence_id']}").json()["text"]
            == message
        )
        empty = post_identity("demo_studio", "empty")
        assert (
            client.get(f"/v1/posts/{empty}/tags").json()["status"]
            == "insufficient_text"
        )
        assert client.get("/v1/posts/unknown/tags").status_code == 404
        assert client.get(endpoint, headers={"Authorization": ""}).status_code == 401

        assert wait_job(client, queue(client, manifest))["status"] == "completed"
        wait_for(client, lambda value: value["tags_pending"] == 0)
        assert client.get(endpoint).json() == baseline
        assert client.put(endpoint, json={"add": ["!!!"]}).status_code == 422
        assert client.put(endpoint, json={"hide": ["custom:bad"]}).status_code == 422
        assert client.put(endpoint, json={"add": ["a"] * 25}).status_code == 422
        edit = client.put(
            endpoint, json={"add": ["Campanha Verão"], "hide": ["topic:sunscreen"]}
        )
        assert edit.status_code == 200, edit.text
        assert edit.json()["hidden"] == ["topic:sunscreen"]
        search = "/v1/search"
        assert client.get(search, params={"tag": "topic:sunscreen"}).json() == []
        assert (
            client.get(search, params={"tag": "custom:campanha-verao"}).json()[0][
                "post_id"
            ]
            == name
        )
        changed = write_bundle(
            tmp_path, [post("topic", caption="SPF50 and unscented.")]
        )
        assert wait_job(client, queue(client, changed))["status"] == "completed"
        wait_for(client, lambda value: value["tags_pending"] == 0)
        assert client.get(f"/v1/evidence/{evidence['evidence_id']}").status_code == 404
        edited = client.get(endpoint).json()
        assert {item["id"] for item in edited["tags"]} == {
            "custom:campanha-verao",
            "topic:fragrance-free",
        }
        assert edited["hidden"] == ["topic:sunscreen"]
        assert client.put(endpoint, json={}).status_code == 200
        assert (
            client.get(search, params={"tag": "topic:sunscreen"}).json()[0]["post_id"]
            == name
        )


def test_search_modes_filters_and_cli(tmp_path):
    pytest.importorskip("numpy")
    store = Store(tmp_path / "archive.sqlite3")
    archive = write_bundle(
        tmp_path,
        [
            post(
                "older",
                published_on="2024-02-29",
                post_type="reel",
                caption="Rotina #Beleza",
                transcript=[
                    transcript("protetor solar com zinco"),
                    transcript("protetor solar", 2400),
                ],
            ),
            post("later", caption="My sunscreen", post_type="text"),
            post("off-topic", caption="Discount codes and cooking recipes."),
        ],
    )
    other = write_bundle(
        tmp_path,
        [post("outsider", caption="Use zinc sunscreen")],
        name="other.json",
        creator="other",
    )
    with client_for(store, enrichment=Enrichment(store, FakeModel())) as client:
        for bundle in (archive, other):
            assert wait_job(client, queue(client, bundle))["status"] == "completed"
        progress = wait_for(
            client,
            lambda value: value["passages_pending"] == value["tags_pending"] == 0,
        )
        assert progress["vectors"] == 6
        endpoint = "/v1/search"
        params = {
            "q": "zinc",
            "mode": "hybrid",
            "creator": "@DEMO_STUDIO",
            "start": "2024-02-29",
            "end": "2024-02-29",
            "post_type": "reel",
            "source_kind": "transcript",
            "language": "PT",
            "tag": "hashtag:beleza",
        }
        response = client.get(endpoint, params=params)
        assert response.status_code == 200, response.text
        rows = response.json()
        assert [item["source_id"] for item in rows] == ["older"]
        assert rows[0]["start_ms"] == 1200
        span = rows[0].pop("matched_span")
        assert (
            rows[0]["text"][span["start_char"] : span["end_char"]]
            == "protetor solar com zinco"
        )
        assert client.get(f"/v1/evidence/{rows[0]['evidence_id']}").json() == rows[0]
        assert client.get(endpoint, params={**params, "language": "en"}).json() == []
        assert (
            client.get(endpoint, params={**params, "tag": "topic:fitness"}).json() == []
        )
        assert client.get(endpoint, params={**params, "mode": "keyword"}).json() == []
        assert (
            client.get(
                endpoint, params={**params, "q": "solar", "mode": "keyword"}
            ).json()[0]["source_id"]
            == "older"
        )
        cli = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "peitho",
                "--db",
                str(store.database),
                "search",
                "--tag",
                "hashtag:beleza",
                "--from",
                "2024-02-29",
                "--json",
            ],
            text=True,
        )
        assert "older" in cli and "outsider" not in cli


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"q": "_?!"},
        {"q": "a" * 501},
        {"q": "solar", "limit": 0},
        {"q": "solar", "limit": 101},
        {"q": "solar", "mode": "approx"},
        {"q": "solar", "creator": "'; DROP TABLE posts"},
        {"q": "solar", "language": ""},
        {"q": "solar", "language": "pt|en"},
        {"q": "solar", "start": "2026-03-01", "end": "2026-02-01"},
        {"q": "solar", "start": "2025-02-29"},
        {"q": "solar", "post_type": "movie"},
        {"q": "solar", "source_kind": "blog"},
        {"tag": "#solar"},
    ],
)
def test_invalid_search_parameters_have_typed_errors(tmp_path, params):
    store = Store(tmp_path / "archive.sqlite3")
    with client_for(store, enrichment=Enrichment(store, MissingModel())) as client:
        response = client.get("/v1/search", params=params)
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "invalid_request"


def test_model_unavailable_keeps_keyword_search_and_backlog(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    with client_for(store, enrichment=Enrichment(store, MissingModel())) as client:
        archive = write_bundle(
            tmp_path,
            [post("test", caption="Thyme recipe"), post("other", caption="Roselle")],
        )
        assert wait_job(client, queue(client, archive))["status"] == "completed"
        status = wait_for(client, lambda value: value["tags_pending"] == 0)
        assert status["passages_pending"] == 2 and not status["available"]
        endpoint = "/v1/search"
        hybrid = client.get(endpoint, params={"q": "thyme", "mode": "hybrid"})
        assert hybrid.json() == client.get(endpoint, params={"q": "thyme"}).json()
        assert (
            client.get(
                endpoint, params={"q": 'thyme" OR "roselle', "mode": "hybrid"}
            ).json()
            == []
        )
        response = client.get(endpoint, params={"q": "thyme", "mode": "semantic"})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "embedding_unavailable"
        assert response.json()["error"]["retryable"]


def test_damaged_model_files_fail_search_gracefully(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    path = tmp_path / "damaged"
    path.mkdir()
    (path / "model.onnx").write_bytes(b"invalid ONNX")
    (path / "tokenizer.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("PEITHO_EMBEDDING_MODEL", str(path))
    store = Store(tmp_path / "archive.sqlite3")
    store.initialize()
    with store.connect() as db:
        insert_post(db, "studio", "test", [Passage("caption", "sunscreen test")])
    with client_for(store) as client:
        response = client.get(
            "/v1/search", params={"q": "sunscreen", "mode": "semantic"}
        )
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "embedding_unavailable"
        wait_for(
            client,
            lambda status: not status["available"] and status["passages_pending"] == 1,
        )
        hybrid = client.get("/v1/search", params={"q": "sunscreen", "mode": "hybrid"})
        assert hybrid.json()[0]["source_id"] == "test"


def test_keyword_and_new_imports_continue_during_embedding_inference(tmp_path):
    pytest.importorskip("numpy")
    store = Store(tmp_path / "archive.sqlite3")
    model = FakeModel()
    entered, release = Event(), Event()

    def during_inference():
        entered.set()
        if not release.wait(10):
            raise RuntimeError("Test did not release the embedding worker")

    model.before_write = during_inference
    with client_for(store, enrichment=Enrichment(store, model)) as client:
        bundle = write_bundle(tmp_path, [post("first", caption="Sunscreen trial")])
        try:
            assert wait_job(client, queue(client, bundle))["status"] == "completed"
            assert entered.wait(5)
            response = client.get(
                "/v1/search", params={"q": "sunscreen", "mode": "keyword"}
            )
            assert response.json()[0]["source_id"] == "first"
            assert client.get("/v1/retrieval/status").json()["passages_pending"] == 1
            later = write_bundle(
                tmp_path, [post("later", caption="Airfare plans")], name="later.json"
            )
            assert wait_job(client, queue(client, later))["status"] == "completed"
            assert (
                client.get("/v1/search", params={"q": "airfare"}).json()[0]["source_id"]
                == "later"
            )
        finally:
            model.before_write = None
            release.set()
        wait_for(
            client,
            lambda status: status["passages_pending"] == 0 and status["vectors"] == 2,
        )


def test_v1_migration_and_interrupted_window_checkpoint(tmp_path):
    pytest.importorskip("numpy")
    store = Store(tmp_path / "old.sqlite3")
    text = "many " + "a" * 125
    with store.connect() as db:
        db.executescript(SCHEMA + "PRAGMA user_version=1;")
        key = insert_post(db, "sample", "legacy", [Passage("caption", text)])
        evidence_id = db.execute("SELECT public_id FROM passages").fetchone()[0]
    store.initialize()
    with sqlite3.connect(next(tmp_path.glob("old.sqlite3.v1-*.bak"))) as backup:
        assert backup.execute("PRAGMA user_version").fetchone()[0] == 1
        assert (
            backup.execute("SELECT public_id FROM passages").fetchone()[0]
            == evidence_id
        )
    assert tag_batch(store) == 1
    worker = Enrichment(store, FakeModel())
    assert worker.embed_batch(worker.model.identity()) == 1
    assert worker.status()["vectors"] == EMBED_BATCH
    assert worker.status()["passages_pending"] == 1
    restarted = Enrichment(Store(store.database), FakeModel())
    assert restarted.embed_batch(restarted.model.identity()) == 1
    assert restarted.embed_batch(restarted.model.identity()) == 0
    assert restarted.status()["vectors"] == EMBED_BATCH + 3
    row = Retrieval(store, restarted).find("sunscreen", mode="semantic")[0]
    assert (row["post_id"], row["evidence_id"]) == (key, evidence_id)
    restarted.model.key = "fixture-v2"
    assert restarted.status()["passages_pending"] == 1
    assert restarted.embed_batch(restarted.model.identity()) == 1
    assert restarted.status()["vectors"] == EMBED_BATCH
    assert restarted.prune(restarted.model.identity()) == EMBED_BATCH + 3
    assert restarted.prune(restarted.model.identity()) == 0


def test_replaced_passage_during_embedding_cannot_commit_stale_vector(tmp_path):
    pytest.importorskip("numpy")
    store = Store(tmp_path / "race.sqlite3")
    store.initialize()
    with store.connect() as db:
        key = insert_post(db, "sample", "race", [Passage("caption", "old sunscreen")])
    model = FakeModel()
    worker = Enrichment(store, model)

    def replace():
        with store.connect() as db:
            post_id = db.execute(
                "SELECT id FROM posts WHERE public_id=?", (key,)
            ).fetchone()[0]
            db.execute("DELETE FROM passages WHERE post_id=?", (post_id,))
            add_passages(
                db, post_id, key, "provided", [Passage("caption", "new airfare")]
            )
        model.before_write = None

    model.before_write = replace
    assert worker.embed_batch(model.identity()) == 1
    assert worker.status()["vectors"] == 0
    assert worker.embed_batch(model.identity()) == 1
    assert (
        Retrieval(store, worker).find("sunscreen", mode="semantic")[0]["text"]
        == "new airfare"
    )


def test_native_index_generation_tail_and_rollback(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("turbovec")
    store = Store(tmp_path / "native.sqlite3")
    store.initialize()
    with store.connect() as db:
        insert_post(db, "studio", "legacy", [Passage("caption", "garden")])
    worker = Enrichment(store, FakeModel())
    key = worker.model.identity()
    assert worker.embed_batch(key) == 1
    first = worker.vectors.build(key, force=True)
    with store.connect() as db:
        tail = insert_post(db, "studio", "tail", [Passage("caption", "sunscreen")])
    assert worker.embed_batch(key) == 1
    find = Retrieval(store, worker).find
    assert find("sunscreen", mode="semantic", limit=1)[0]["post_id"] == tail
    assert worker.vectors.build(key, force=True, interrupted=lambda: True) is None
    assert worker.vectors.cached_name == first["name"]
    second = worker.vectors.build(key, force=True)
    assert second["vectors"] == 2
    (store.work / second["name"]).write_bytes(b"invalid native index fixture")
    restarted = Enrichment(store, FakeModel())
    assert (
        Retrieval(store, restarted).find("sunscreen", mode="semantic", limit=1)[0][
            "post_id"
        ]
        == tail
    )
    assert restarted.vectors.cached_name == first["name"]
    repaired = restarted.vectors.build(key, force=True)
    with store.connect(read_only=True) as db:
        assert [
            row["name"]
            for row in db.execute("SELECT name FROM vector_generations ORDER BY slot")
        ] == [repaired["name"], first["name"]]
    assert not (store.work / second["name"]).exists()
    (store.work / repaired["name"]).write_bytes(b"bad replacement")
    (store.work / first["name"]).write_bytes(b"also corrupt")
    exact = Enrichment(store, FakeModel())
    assert (
        Retrieval(store, exact).find("sunscreen", mode="semantic", limit=1)[0][
            "post_id"
        ]
        == tail
    )
    assert exact.vectors.cached_name is None
    with store.connect() as db:
        db.execute("DELETE FROM posts WHERE public_id=?", (tail,))
    assert (
        find("sunscreen", mode="semantic", scope=Scope(creator="studio"))[0][
            "source_id"
        ]
        == "legacy"
    )


def test_noisy_tags_stay_bounded_and_preserve_late_topic_evidence(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    store.initialize()
    noisy = "#Cafe\u0301 @example.org " + " ".join(f"#noise{i}" for i in range(50))
    text = "☀️ This sunscreen is fragrance-free."
    with store.connect() as db:
        key = insert_post(
            db,
            "studio",
            "test",
            [Passage("caption", noisy)]
            + [Passage("transcript", text, index * 1000) for index in range(10)],
        )
    assert tag_batch(store) == 1
    tags = {tag["id"]: tag for tag in read_tags(store, key)["tags"]}
    assert len(tags) <= MAX_TAGS
    assert {
        "hashtag:cafe",
        "account:example.org",
        "topic:sunscreen",
        "topic:fragrance-free",
    } <= tags.keys()
    assert tags["hashtag:cafe"]["evidence"][0]["quote"] == "#Cafe\u0301"
    offsets = tags["topic:fragrance-free"]["evidence"]
    assert len(offsets) == MAX_EVIDENCE
    assert all(
        text[item["start_char"] : item["end_char"]] == "fragrance-free"
        for item in offsets
    )


def test_extracted_tag_disappears_while_replacement_media_is_processing(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    engine = ControlledMedia()
    runner = JobRunner(store, engine)
    path = tmp_path / "slide.png"
    path.write_bytes(b"paid partnership")
    bundle = write_bundle(
        tmp_path,
        [post("slide", caption="Review", media=[{"kind": "image", "path": path.name}])],
    )
    with client_for(store, runner, Enrichment(store, MissingModel())) as client:
        engine.allow.set()
        assert wait_job(client, queue(client, bundle))["status"] == "completed"
        wait_for(client, lambda value: value["tags_pending"] == 0)
        response = client.get(
            "/v1/search",
            params={"q": "partnership", "tag": "topic:sponsorship-disclosure"},
        )
        assert response.json()[0]["source_kind"] == "ocr"
        citation = response.json()[0]["evidence_id"]
        engine.started.clear()
        engine.allow.clear()
        path.write_bytes(b"travel itinerary")
        job = queue(client, bundle)
        try:
            assert engine.started.wait(10)
            assert client.get(f"/v1/evidence/{citation}").status_code == 404
            assert (
                client.get(
                    "/v1/search", params={"tag": "topic:sponsorship-disclosure"}
                ).json()
                == []
            )
        finally:
            engine.allow.set()
        assert wait_job(client, job)["status"] == "completed"
        wait_for(client, lambda value: value["tags_pending"] == 0)
        assert client.get(
            "/v1/search", params={"q": "itinerary", "tag": "topic:travel"}
        ).json()
