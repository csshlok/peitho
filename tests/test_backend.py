from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from threading import Event

import psutil
from fastapi.testclient import TestClient

from peitho.api import create_app
from peitho.archive import run_import, search
from peitho.jobs import JobRunner, workspace_writer
from peitho.media import Extraction, MediaError, MediaInterrupted
from peitho.store import Passage, Store

TOKEN = "test-only-token" * 4
DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo-creator.json"
STATES = {"completed", "blocked", "paused", "failed", "cancelled"}


def write_bundle(directory, posts, name="bundle.json", creator="demo_studio"):
    path = directory / name
    payload = {"schema_version": 1, "creator": creator, "posts": posts}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def post(id, **fields):
    return {
        "id": id,
        "published_on": "2026-11-18",
        "permalink": f"https://example.invalid/{id}",
        **fields,
    }


def wait_job(client, job_id, desired=None):
    until = time.monotonic() + 15
    while time.monotonic() < until:
        response = client.get(f"/v1/jobs/{job_id}")
        assert response.status_code == 200, response.text
        value = response.json()
        if value["status"] in (desired or STATES):
            return value
        time.sleep(0.02)
    raise AssertionError(f"Import did not reach {desired or STATES}: {value}")


def queue(client, bundle):
    result = client.post("/v1/imports", json={"manifest": str(bundle)})
    assert result.status_code == 202, result.text
    return result.json()["id"]


def client_for(store, runner=None, enrichment=None, answer_model=None):
    return TestClient(
        create_app(
            store,
            TOKEN,
            "test-launch",
            runner=runner,
            enrichment=enrichment,
            answer_model=answer_model,
        ),
        base_url="http://127.0.0.1",
        headers={"Authorization": f"Bearer {TOKEN}"},
    )


class ControlledMedia:
    def __init__(self):
        self.started = Event()
        self.allow = Event()
        self.calls = []
        self.available = True

    def identity(self, kind):
        if not self.available:
            raise MediaError("blocked", "setup", "Engine setup is required.")
        return f"engine:{kind}:1"

    def extract(self, kind, path, engine, slide, interrupted):
        self.started.set()
        while not self.allow.wait(0.01):
            if interrupted():
                raise MediaInterrupted()
        data = path.read_bytes()
        self.calls.append(data)
        if data == b"broken":
            raise MediaError(
                "failed", "invalid_audio", "Could not decode the video or audio."
            )
        if data == b"silent":
            return Extraction("no_speech", [], 1000)
        if kind == "image":
            return Extraction(
                "recognized", [Passage("ocr", data.decode(), slide=slide)]
            )
        return Extraction(
            "transcribed",
            [Passage("transcript", data.decode(), 100, 200, slide, "pt", 0.85)],
            250,
            "pt",
            0.85,
        )


def media_bundle(tmp_path):
    for file, payload in (
        ("speech.mp4", b"lantern"),
        ("slide.png", b"meadow"),
        ("bad.mp4", b"broken"),
        ("silent.mp4", b"silent"),
    ):
        (tmp_path / file).write_bytes(payload)
    return write_bundle(
        tmp_path,
        [
            post(
                "first",
                caption="lighthouse",
                post_type="carousel",
                media=[
                    {"kind": "image", "path": "slide.png"},
                    {"kind": "video", "path": "speech.mp4"},
                ],
            ),
            post(
                "broken", caption="beacon", media=[{"kind": "video", "path": "bad.mp4"}]
            ),
            post("quiet", media=[{"kind": "video", "path": "silent.mp4"}]),
            post("missing", post_type="reel"),
        ],
    )


def test_api_and_cli_parity_and_repeat_import(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    with client_for(store) as client:
        assert client.get("/health", headers={"Authorization": ""}).json()["alive"]
        assert (
            client.get(
                "/v1/search", params={"q": "Valeora"}, headers={"Authorization": ""}
            ).status_code
            == 401
        )
        assert client.get("/v1/system/identity").json()["launch_id"] == "test-launch"
        assert (
            client.get("/v1/openapi.json").json()["info"]["title"] == "Peitho Backend"
        )
        first = wait_job(client, queue(client, DEMO))
        baseline = client.get(
            "/v1/search", params={"q": "Valeora", "creator": "@DEMO_STUDIO"}
        ).json()
        assert first["published_posts"] == 3
        assert len(baseline) == 2
        assert sorted(row["start_ms"] or 0 for row in baseline) == [0, 12400]
        output = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "peitho",
                "--db",
                str(store.database),
                "search",
                "Valeora",
                "--json",
            ],
            text=True,
        )
        assert json.loads(output) == baseline
        assert (
            client.get(f"/v1/evidence/{baseline[0]['evidence_id']}").json()
            == baseline[0]
        )
        repeat = wait_job(client, queue(client, DEMO))
        assert repeat["status"] == "completed"
        assert client.get("/v1/search", params={"q": "Valeora"}).json() == baseline
        assert client.get("/v1/search", params={"q": "manha"}).json()
        assert client.get("/v1/creators").json()["items"][0]["posts"] == 3


def test_validation_is_atomic_across_batches(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    runner = JobRunner(store, batch_size=1)
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"schema_version": 1, "creator": "demo_studio"},
                post("winter-skincare", caption="replacementword"),
                post("extra", media=[{"kind": "image", "path": "../outside.png"}]),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with client_for(store, runner) as client:
        wait_job(client, queue(client, DEMO))
        baseline = client.get("/v1/search", params={"q": "Valeora"}).json()
        failure = wait_job(client, queue(client, invalid))
        assert (
            failure["status"] == "failed"
            and failure["error_code"] == "invalid_manifest"
        )
        assert failure["total_posts"] == 1 and failure["published_posts"] == 0
        assert "post 2" in failure["error"]
        assert client.get("/v1/search", params={"q": "Valeora"}).json() == baseline
        assert client.get("/v1/search", params={"q": "replacementword"}).json() == []
        duplicate = write_bundle(tmp_path, [post("same"), post("same")])
        failed = wait_job(client, queue(client, duplicate))
        assert failed["status"] == "failed" and "duplicate post id" in failed["error"]


def test_populated_prototype_migrates_with_wal_backup(tmp_path):
    store = Store(tmp_path / "legacy.sqlite3")
    with sqlite3.connect(store.database) as connection:
        connection.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE posts (id INTEGER PRIMARY KEY, creator TEXT, source_id TEXT, published_on TEXT, permalink TEXT, UNIQUE (creator,source_id));
            CREATE VIRTUAL TABLE evidence USING fts5(text, post_id UNINDEXED, start_ms UNINDEXED);
            INSERT INTO posts VALUES (15,'demo_studio','legacy','2026-11-18','https://example.invalid/legacy');
            INSERT INTO evidence VALUES ('Original phrase',15,12400);
        """)
        assert search(store.database, "phrase", None, 10)[0]["start_ms"] == 12400
        with client_for(store) as client:
            result = client.get("/v1/search", params={"q": "phrase"}).json()[0]
            assert result["start_ms"] == 12400
            new = write_bundle(
                tmp_path,
                [
                    post(
                        "legacy",
                        transcript=[{"start_ms": 12400, "text": "Original phrase"}],
                    )
                ],
            )
            wait_job(client, queue(client, new))
            repeated = client.get("/v1/search", params={"q": "phrase"}).json()[0]
            assert repeated["evidence_id"] == result["evidence_id"]
        assert len(list(tmp_path.glob("legacy.sqlite3.v0-*.bak"))) == 1
        backup = next(tmp_path.glob("legacy.sqlite3.v0-*.bak"))
        assert search(backup, "phrase", None, 10)[0]["start_ms"] == 12400
    connection.close()


def test_media_status_pause_resume_reuse_and_change(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    media = ControlledMedia()
    bundle = media_bundle(tmp_path)
    runner = JobRunner(store, media=media)
    with client_for(store, runner) as client:
        job = queue(client, bundle)
        assert media.started.wait(5)
        assert client.get("/v1/search", params={"q": "lighthouse"}).json()
        assert client.post(f"/v1/jobs/{job}/pause").status_code == 200
        assert wait_job(client, job)["status"] == "paused"
        assert not media.calls
        media.allow.set()
        assert client.post(f"/v1/jobs/{job}/resume").status_code == 200
        result = wait_job(client, job)
        assert result["status"] == "completed"
        assert result["media"] == {
            "total": 5,
            "failed": 1,
            "no_speech": 1,
            "recognized": 1,
            "transcribed": 1,
            "unavailable": 1,
        }
        source = client.get("/v1/search", params={"q": "lantern"}).json()[0]
        assert (
            source["start_ms"],
            source["end_ms"],
            source["slide"],
            source["language"],
        ) == (100, 200, 2, "pt")
        assert (
            client.get(
                "/v1/search", params={"q": "meadow", "source_kind": "ocr"}
            ).json()[0]["slide"]
            == 1
        )
        page = client.get(f"/v1/jobs/{job}/media", params={"limit": 2}).json()
        assert len(page["items"]) == 2 and page["next_after"] is not None
        assert not list(store.work.glob("media-*"))
        assert wait_job(client, queue(client, bundle))["status"] == "completed"
        assert media.calls.count(b"lantern") == 1 and media.calls.count(b"meadow") == 1
        assert client.get("/v1/search", params={"q": "lantern"}).json() == [source]
        (tmp_path / "speech.mp4").write_bytes(b"sparrow")
        assert wait_job(client, queue(client, bundle))["status"] == "completed"
        assert client.get("/v1/search", params={"q": "lantern"}).json() == []
        assert client.get(f"/v1/evidence/{source['evidence_id']}").status_code == 404
        assert client.get("/v1/search", params={"q": "sparrow"}).json()


def test_missing_engine_blocks_its_media_and_resumes(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    media = ControlledMedia()
    media.available = False
    media.allow.set()
    with client_for(store, JobRunner(store, media=media)) as client:
        job = queue(client, media_bundle(tmp_path))
        blocked = wait_job(client, job)
        assert blocked["status"] == "blocked" and blocked["media"]["blocked"] == 4
        assert client.get("/v1/search", params={"q": "beacon"}).json()
        media.available = True
        client.post(f"/v1/jobs/{job}/resume").raise_for_status()
        assert wait_job(client, job)["media"]["transcribed"] == 1


def test_cancelled_import_releases_same_creator_queue(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    media = ControlledMedia()
    with client_for(store, JobRunner(store, media=media)) as client:
        first = queue(client, media_bundle(tmp_path))
        assert media.started.wait(5)
        client.post(f"/v1/jobs/{first}/pause").raise_for_status()
        assert wait_job(client, first)["status"] == "paused"
        other = queue(client, DEMO)
        client.post(f"/v1/jobs/{first}/cancel").raise_for_status()
        assert wait_job(client, first)["status"] == "cancelled"
        assert wait_job(client, other)["status"] == "completed"


def test_forced_stop_during_media_recovers_only_pending_items(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    bundle = media_bundle(tmp_path)
    marker = tmp_path / "processing"
    with workspace_writer(store):
        store.initialize()
        runner = JobRunner(store)
        job = runner.queue(bundle)
    code = """
import os, sys, time
from pathlib import Path
from peitho.jobs import JobRunner, workspace_writer
from peitho.media import Extraction
from peitho.store import Store, Passage
class Media:
    def identity(self, kind):
        return f'engine:{kind}:1'
    def extract(self, kind, path, engine, slide, interrupted):
        if kind == 'video':
            Path(sys.argv[2]).write_text(str(os.getpid()))
            time.sleep(60)
        return Extraction('recognized', [Passage('ocr', 'meadow', slide=slide)])
store = Store(Path(sys.argv[1]))
with workspace_writer(store):
    runner = JobRunner(store, Media())
    while runner.step():
        pass
"""
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(store.database), str(marker)]
    )
    worker = None
    try:
        until = time.monotonic() + 15
        while not marker.exists() and time.monotonic() < until and child.poll() is None:
            time.sleep(0.02)
        assert marker.exists()
        worker = psutil.Process(int(marker.read_text()))
        evidence = search(store.database, "meadow", None, 10)
        assert len(evidence) == 1 and list(store.work.glob("media-*"))
    finally:
        if worker is not None and worker.is_running():
            worker.kill()
            worker.wait(timeout=10)
        elif child.poll() is None:
            child.kill()
        child.wait(timeout=10)
    media = ControlledMedia()
    media.allow.set()
    with workspace_writer(store):
        restarted = JobRunner(store, media=media)
        restarted.recover()
        result = run_import(restarted, job)
        assert result["status"] == "completed"
    assert b"meadow" not in media.calls and b"lantern" in media.calls
    assert search(store.database, "meadow", None, 10) == evidence
    assert len(search(store.database, "lantern", None, 10)) == 1
    assert not list(store.work.glob("media-*"))
