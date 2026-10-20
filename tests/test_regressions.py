import io

import pytest
from test_backend import post, write_bundle
from test_retrieval import MissingModel

from peitho.archive import run_import, search
from peitho.detection import Detector
from peitho.enrichment import Enrichment
from peitho.jobs import JobRunner
from peitho.media import Extraction, LocalMedia, MediaError
from peitho.questions import Questions
from peitho.retrieval import Retrieval
from peitho.review import Profile, ReviewAction, Reviews
from peitho.store import Passage, Store


class Engine:
    def __init__(self):
        self.error = None

    def identity(self, kind):
        if self.error:
            raise self.error
        return "engine:1"

    def extract(self, *_args):
        return Extraction(
            "recognized", [Passage("ocr", "Paid partnership with Valeora")]
        )


class NoModel:
    def select(self, _packet):
        return None


def workspace(tmp_path, media=None, **options):
    store = Store(tmp_path / "archive.sqlite3")
    store.initialize()
    return store, JobRunner(store, media or Engine(), **options)


def drain(runner):
    while runner.step():
        pass


def questions(store, retrieval=None, model=None):
    return Questions(
        store,
        retrieval or Retrieval(store, Enrichment(store, MissingModel())),
        model or NoModel(),
    )


def image_bundle(tmp_path, name="bundle.json"):
    (tmp_path / "slide.png").write_bytes(b"slide")
    media = [{"kind": "image", "path": "slide.png"}]
    return write_bundle(tmp_path, [post("one", media=media)], name=name)


def found(store, word="Valeora"):
    return search(store.database, word, None, 10)


def test_corrupt_png_fails_that_item_only(tmp_path):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(buffer, "PNG")
    data = bytearray(buffer.getvalue())
    data[data.index(b"IDAT") + 6] ^= 0xFF

    class Real(LocalMedia):
        def identity(self, kind):
            return "real:1"

        def ocr_files(self):
            return tmp_path / "tesseract", [tmp_path / "eng"]

    _, runner = workspace(tmp_path, Real(tmp_path / "models"))
    (tmp_path / "bad.png").write_bytes(bytes(data))
    media = [{"kind": "image", "path": "bad.png"}]
    job = runner.queue(write_bundle(tmp_path, [post("one", media=media)]))
    drain(runner)
    status = runner.status(job)
    assert status["status"] == "completed" and status["media"]["failed"] == 1


def test_unexpected_engine_error_does_not_stop_the_worker(tmp_path):
    class Broken(Engine):
        def extract(self, *_args):
            raise SyntaxError("decoder bug")

    _, runner = workspace(tmp_path, Broken())
    first = runner.queue(image_bundle(tmp_path))
    drain(runner)
    assert runner.status(first)["media"]["failed"] == 1


def test_unexpected_stage_error_fails_the_job(tmp_path, monkeypatch):
    _, runner = workspace(tmp_path)

    def explode(_job):
        raise RecursionError("too deep")

    monkeypatch.setattr(runner, "validate", explode)
    job = runner.queue(write_bundle(tmp_path, [post("one", caption="x")]))
    drain(runner)
    assert runner.status(job)["status"] == "failed"


@pytest.mark.parametrize(
    "question",
    [
        "Does this creator recommend Valeora?",
        "Any mention of Valeora?",
        "Have they discussed Valeora?",
        "Has she promoted anything from Valeora?",
        "Ela recomenda Valeora?",
    ],
)
def test_question_phrasing_is_not_a_required_term(tmp_path, question):
    store, runner = workspace(tmp_path)
    run_import(
        runner,
        runner.queue(
            write_bundle(tmp_path, [post("one", caption="I love Valeora cream.")])
        ),
    )
    assert questions(store).ask("demo_studio", question)["status"] == "supported"


class Semantic:
    def __init__(self, store):
        self.store = store

    def find(self, *_args, **_kwargs):
        return search(self.store.database, "noturno", None, 5)


def test_semantic_only_matches_are_offered_without_claiming_support(tmp_path):
    store, runner = workspace(tmp_path)
    quote = "Uso este creme noturno antes de dormir."
    run_import(
        runner,
        runner.queue(write_bundle(tmp_path, [post("one", caption=quote)])),
    )
    question = "Has this creator talked about a night cream?"
    answer = questions(store, Semantic(store)).ask("demo_studio", question)
    assert answer["status"] == "no_match" and answer["claims"] == []
    assert [item["quote"] for item in answer["related"]] == [quote]
    assert "related" in answer["summary"]

    class Pick:
        def select(self, _packet):
            from peitho.answer_model import Selection

            return Selection(excerpts=[1])

    chosen = questions(store, Semantic(store), Pick()).ask("demo_studio", question)
    assert chosen["status"] == "supported" and chosen["method"] == "model_selected"
    assert chosen["citations"][0]["quote"] == quote and chosen["related"] == []


@pytest.mark.parametrize(
    ("name", "written"),
    [
        ("e.l.f.", "e.l.f."),
        ("L'Oreal", "L’Oréal"),
        ("L'Oreal", "Loreal"),
        ("Dr. Jart", "Dr. Jart"),
        ("Ben & Jerry's", "Ben & Jerry's"),
    ],
)
def test_punctuated_brand_names_are_attributed(name, written):
    profile = Profile(
        brand={"name": "Mine"}, category="x", competitors=[{"name": name}]
    )
    text = f"Sponsored by {written} today"
    results = Detector.compile(profile.model_dump()).scan(
        [{"text": text, "evidence_id": "e", "source_kind": "caption"}]
    )
    (item,) = results.values()
    assert (item["brand"]["name"], item["tier"]) == (name, "disclosed")
    assert written in item["evidence"][0]["quote"]


def test_initialism_brand_does_not_match_the_plain_word():
    profile = Profile(
        brand={"name": "Mine"}, category="x", competitors=[{"name": "e.l.f."}]
    )
    assert not Detector.compile(profile.model_dump()).scan(
        [{"text": "An elf costume", "evidence_id": "e", "source_kind": "caption"}]
    )


def test_cancelled_publish_is_reported_as_incomplete_until_reimported(tmp_path):
    store, runner = workspace(tmp_path, batch_size=1)
    bundle = write_bundle(
        tmp_path, [post("one", caption="hello"), post("two", caption="Valeora")]
    )
    job = runner.queue(bundle)
    while runner.status(job)["published_posts"] < 1:
        runner.step()
    runner.change(job, "cancel")
    runner.step()
    answer = questions(store).ask("demo_studio", "Valeora")
    assert answer["status"] == "insufficient_coverage"
    assert not answer["coverage"]["complete"]
    run_import(runner, runner.queue(bundle))
    assert questions(store).ask("demo_studio", "Valeora")["coverage"]["complete"]


def test_extracted_text_survives_a_running_or_cancelled_reimport(tmp_path):
    store, runner = workspace(tmp_path)
    bundle = image_bundle(tmp_path)
    run_import(runner, runner.queue(bundle))
    job = runner.queue(bundle)
    runner.step()
    runner.step()
    assert runner.status(job)["stage"] == "media"
    assert len(found(store)) == 1
    runner.change(job, "cancel")
    runner.step()
    assert len(found(store)) == 1


def test_media_that_disappears_stays_hidden_on_later_reimports(tmp_path):
    store, runner = workspace(tmp_path)
    bundle = image_bundle(tmp_path)
    run_import(runner, runner.queue(bundle))
    (tmp_path / "slide.png").unlink()
    run_import(runner, runner.queue(bundle))
    assert found(store) == []
    runner.queue(bundle)
    runner.step()
    runner.step()
    assert found(store) == []


def test_identical_reimport_keeps_an_approval(tmp_path):
    store, runner = workspace(tmp_path)
    bundle = image_bundle(tmp_path)
    run_import(runner, runner.queue(bundle))
    reviews = Reviews(store)
    profile = reviews.save_profile(
        Profile(brand={"name": "Mine"}, category="x", competitors=[{"name": "Valeora"}])
    )
    while reviews.step():
        pass
    (finding,) = reviews.list(profile["id"], None, 0, 10)["items"]
    reviews.perform(
        finding["id"], ReviewAction(action="approve", version=finding["version"])
    )
    runner.queue(bundle)
    runner.step()
    runner.step()
    while reviews.step():
        pass
    drain(runner)
    while reviews.step():
        pass
    assert reviews.finding(finding["id"])["status"] == "approved"


def test_json_lines_blank_lines_are_ignored(tmp_path):
    _, runner = workspace(tmp_path, batch_size=1)
    bundle = tmp_path / "bundle.jsonl"
    line = '{"id":"%s","published_on":"2026-01-01","permalink":"https://example.invalid/a"}'
    bundle.write_bytes(
        "\r\n".join(
            ['{"creator":"demo_studio"}', line % "a", "", line % "b", "", "  ", ""]
        ).encode()
    )
    result = run_import(runner, runner.queue(bundle))
    assert result["status"] == "completed" and result["published_posts"] == 2


def test_paused_unvalidated_import_does_not_stall_other_creators(tmp_path):
    _, runner = workspace(tmp_path)
    first = runner.queue(write_bundle(tmp_path, [post("a", caption="x")]))
    runner.change(first, "pause")
    second = runner.queue(
        write_bundle(tmp_path, [post("b", caption="y")], "b.json", "other")
    )
    drain(runner)
    assert runner.status(second)["status"] == "completed"


def test_newer_import_runs_while_an_older_one_waits_for_setup(tmp_path):
    engine = Engine()
    engine.error = MediaError("blocked", "setup", "Engine setup is required.")
    store, runner = workspace(tmp_path, engine)
    first = run_import(runner, runner.queue(image_bundle(tmp_path)))
    assert first["status"] == "blocked"
    second = run_import(
        runner,
        runner.queue(write_bundle(tmp_path, [post("new", caption="fresh")], "n.json")),
    )
    assert second["status"] == "completed" and len(found(store, "fresh")) == 1
