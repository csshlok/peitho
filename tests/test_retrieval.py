import subprocess
import sys
import time

import pytest
from test_backend import (
    client_for,
    post,
    queue,
    wait_job,
    write_bundle,
)

from peitho.embeddings import DIMENSIONS, ModelUnavailable, Window
from peitho.enrichment import EMBED_BATCH, Enrichment
from peitho.store import Passage, Store, add_passages, post_identity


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
