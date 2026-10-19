import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from test_backend import (
    ControlledMedia,
    client_for,
    post,
    queue,
    wait_job,
    write_bundle,
)
from test_retrieval import MissingModel, transcript

from peitho.answer_model import LocalAnswerModel, Selection
from peitho.embeddings import EmbeddingModel
from peitho.enrichment import Enrichment
from peitho.jobs import JobRunner
from peitho.questions import PACKET_BYTES
from peitho.store import Store

ASK = "/v1/creators/demo_studio/ask"
QUESTION = "Has she ever talked about fragrance-free skincare for dry skin?"
QUOTE = "Na minha rotina de pele seca eu uso um hidratante sem fragrância."


def ask(client, question=QUESTION, **params):
    response = client.post(ASK, json={"question": question, **params})
    assert response.status_code == 200, response.text
    return response.json()


def test_question_finds_older_portuguese_reel_in_a_hundred_posts(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    posts = [
        post(
            "older",
            post_type="reel",
            published_on="2023-02-02",
            transcript=[transcript(QUOTE, 12_400)],
        ),
        post("similar", caption="My scented skincare routine for dry skin."),
        *[post(f"new-{i}", caption="A recipe for bread.") for i in range(98)],
    ]
    manifest = write_bundle(tmp_path, posts)
    other = write_bundle(
        tmp_path,
        [post("wrong", caption="Fragrance-free skincare for dry skin.")],
        name="other.json",
        creator="outsider",
    )
    worker = Enrichment(store, MissingModel())
    with client_for(store, enrichment=worker, answer_model=Selector()) as client:
        for bundle in (manifest, other):
            assert wait_job(client, queue(client, bundle))["status"] == "completed"
        answer = ask(client)
        assert answer["status"] == "supported" and answer["method"] == "extractive"
        assert answer["coverage"] == {
            "posts": 100,
            "first_post": "2023-02-02",
            "last_post": "2026-11-18",
            "searchable_posts": 100,
            "caption_posts": 99,
            "transcript_posts": 1,
            "ocr_posts": 0,
            "media": {"image": {}, "video": {}},
            "open_imports": 0,
            "complete": True,
        }
        (citation,) = answer["citations"]
        assert (citation["quote"], citation["start_ms"], citation["source_id"]) == (
            QUOTE,
            12400,
            "older",
        )
        assert answer["claims"] == [
            {"text": QUOTE, "evidence_ids": [citation["evidence_id"]]}
        ]
        source = client.get(f"/v1/evidence/{citation['evidence_id']}").json()
        assert (
            source["text"][citation["start_char"] : citation["end_char"]]
            == citation["quote"]
        )
        negative = ask(client, start="2024-01-01")
        assert negative["status"] == "no_match" and negative["coverage"]["posts"] == 99
        assert negative["claims"] == negative["citations"] == []
        assert ask(client, start="2027-01-01")["status"] == "insufficient_coverage"
        assert (
            client.post(
                "/v1/creators/missing/ask", json={"question": QUESTION}
            ).status_code
            == 404
        )
        assert (
            client.post(
                ASK, json={"question": QUESTION}, headers={"Authorization": ""}
            ).status_code
            == 401
        )


def test_coverage_reports_missing_or_active_media_and_preserves_ocr_citation(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    engine = ControlledMedia()
    path = tmp_path / "slide.png"
    path.write_text("Use protetor solar sem perfume.", encoding="utf-8")
    bundle = write_bundle(
        tmp_path,
        [
            post(
                "slide",
                caption="This is a review",
                post_type="carousel",
                media=[{"kind": "image", "path": path.name, "slide": 3}],
            ),
            post("missing", post_type="video"),
        ],
    )
    with client_for(
        store, JobRunner(store, engine), Enrichment(store, MissingModel())
    ) as client:
        job = queue(client, bundle)
        try:
            assert engine.started.wait(10)
            while_running = ask(client, "Did she talk about sunscreen?")
            assert while_running["status"] == "insufficient_coverage"
            assert while_running["coverage"]["open_imports"] == 1
            assert while_running["coverage"]["media"]["image"]["pending"] == 1
        finally:
            engine.allow.set()
        assert wait_job(client, job)["status"] == "completed"
        answer = ask(client, "Did she talk about fragrance-free sunscreen?")
        assert answer["status"] == "supported" and not answer["coverage"]["complete"]
        assert answer["coverage"]["ocr_posts"] == 1
        assert answer["coverage"]["media"]["video"]["unavailable"] == 1
        (citation,) = answer["citations"]
        assert (citation["source_kind"], citation["slide"], citation["quote"]) == (
            "ocr",
            3,
            "Use protetor solar sem perfume.",
        )


class Selector:
    def __init__(self):
        self.choice = None
        self.packet = None
        self.before_return = None

    def select(self, packet):
        self.packet = packet
        if self.before_return:
            self.before_return()
        return self.choice


def test_compact_packets_model_selection_and_revalidation(tmp_path):
    model = Selector()
    store = Store(tmp_path / "archive.sqlite3")
    body = (
        "☀ "
        + ("Long personal narrative with irrelevant details. " * 26)
        + ("I do not use this fragrance-free sunscreen. " + "É " * 175)
    )
    other = "A fragrance-free sunscreen worked for someone else."
    with client_for(
        store, enrichment=Enrichment(store, MissingModel()), answer_model=model
    ) as client:
        bundle = write_bundle(
            tmp_path, [post("long", caption=body), post("context", caption=other)]
        )
        assert wait_job(client, queue(client, bundle))["status"] == "completed"
        baseline = ask(client, "Has she mentioned fragrance-free sunscreen?")
        assert any("do not use" in item["quote"] for item in baseline["citations"])
        packet = json.loads(model.packet)
        assert len(model.packet.encode("utf-8")) <= PACKET_BYTES
        assert len(packet["excerpts"]) == 2
        assert sum(len(item["quote"]) for item in packet["excerpts"]) < len(body)
        for invalid in (
            Selection(excerpts=[500]),
            Selection(excerpts=[1, 1]),
            {"excerpts": [1], "claims": ["unverified"]},
        ):
            model.choice = invalid
            assert (
                ask(client, "Has she mentioned fragrance-free sunscreen?") == baseline
            )
        model.choice = Selection(excerpts=[2])
        chosen = ask(client, "Has she mentioned fragrance-free sunscreen?")
        assert chosen["method"] == "model_selected"
        assert len(chosen["citations"]) == 1
        assert all(
            claim["text"] in {value["quote"] for value in baseline["citations"]}
            for claim in chosen["claims"]
        )
        removed = chosen["citations"][0]["evidence_id"]

        def replace():
            with store.connect() as db:
                db.execute("DELETE FROM passages WHERE public_id=?", (removed,))

        model.before_return = replace
        result = ask(client, "Has she mentioned fragrance-free sunscreen?")
        assert result["method"] == "extractive"
        assert removed not in {value["evidence_id"] for value in result["citations"]}
        assert len(result["citations"]) == 1


@pytest.mark.parametrize(
    "body",
    [
        {"question": "?"},
        {"question": ""},
        {"question": "x" * 501},
        {"question": "Has she said?"},
        {"question": "has she discussed \x00"},
        {"question": QUESTION, "start": "2024-03-01", "end": "2024-02-01"},
        {"question": QUESTION, "start": "2024-02-30"},
        {"question": QUESTION, "creator": "outsider"},
    ],
)
def test_invalid_questions(tmp_path, body):
    store = Store(tmp_path / "archive.sqlite3")
    with client_for(store, enrichment=Enrichment(store, MissingModel())) as client:
        bundle = write_bundle(tmp_path, [post("demo", caption=QUOTE)])
        assert wait_job(client, queue(client, bundle))["status"] == "completed"
        assert client.post(ASK, json=body).status_code == 422


def test_loopback_model_http_contract_and_malformed_responses(monkeypatch):
    received = []

    class Handler(BaseHTTPRequestHandler):
        replies = iter(
            [
                (200, {"done": True, "response": '{"excerpts":[1]}'}),
                (200, {"done": True, "response": '{"excerpts":[true]}'}),
                (200, {"done": True, "response": '{"excerpts":[1],"claims":["fake"]}'}),
                (200, {"done": False, "response": '{"excerpts":[1]}'}),
                (200, {"done": True, "response": "x" * 32_769}),
                (307, {}),
            ]
        )

        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, body))
            status, result = next(self.replies)
            self.send_response(status)
            if status == 307:
                self.send_header("Location", "https://example.invalid")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv("PEITHO_ANSWER_PORT", str(server.server_port))
        monkeypatch.setenv("PEITHO_ANSWER_MODEL", "local-test")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            model = LocalAnswerModel()
            assert model.select('{"excerpts":[]}') == Selection(excerpts=[1])
            assert all(model.select("{}") is None for _ in range(5))
            monkeypatch.setenv("PEITHO_ANSWER_MODEL", "remote:cloud")
            assert LocalAnswerModel().select("{}") is None
        finally:
            server.shutdown()
            thread.join()
    assert {path for path, _ in received} == {"/api/generate"}
    assert received[0][1]["format"]["additionalProperties"] is False


@pytest.mark.skipif(
    os.getenv("PEITHO_RUN_ANSWER_MODEL_TESTS") != "1",
    reason="requires a local Ollama model",
)
def test_real_local_answer_generation_with_e5(tmp_path, monkeypatch):
    model_path = Path(__file__).resolve().parents[1] / ".peitho" / "models"
    store = Store(tmp_path / "archive.sqlite3")
    worker = Enrichment(store, EmbeddingModel(model_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    runtime = LocalAnswerModel()
    compact = []

    class MeasuredModel:
        def select(self, packet):
            compact.append(packet)
            return runtime.select(packet)

    full_text = "Hoje mostrei várias receitas de pão e café. " * 42 + QUOTE
    with client_for(store, enrichment=worker, answer_model=MeasuredModel()) as client:
        bundle = write_bundle(
            tmp_path, [post("original", transcript=[transcript(full_text, 12400)])]
        )
        assert wait_job(client, queue(client, bundle))["status"] == "completed"
        answer = ask(client)
        assert answer["status"] == "supported"
        assert answer["method"] == "model_selected"
        assert QUOTE in answer["citations"][0]["quote"]
        assert answer["citations"][0]["start_ms"] == 12400
    baseline = json.dumps(
        {"question": QUESTION, "excerpts": [{"number": 1, "quote": full_text}]},
        ensure_ascii=False,
    )
    fuller = runtime.select(baseline)
    assert len(compact[0].encode()) < len(baseline.encode())
    print(
        json.dumps(
            {
                "compact_bytes": len(compact[0].encode()),
                "fuller_bytes": len(baseline.encode()),
                "compact_hit": True,
                "fuller_hit": fuller == Selection(excerpts=[1]),
            }
        ),
        flush=True,
    )
