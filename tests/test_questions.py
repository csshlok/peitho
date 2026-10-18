from test_backend import (
    ControlledMedia,
    client_for,
    post,
    queue,
    wait_job,
    write_bundle,
)
from test_retrieval import MissingModel, transcript

from peitho.enrichment import Enrichment
from peitho.jobs import JobRunner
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
