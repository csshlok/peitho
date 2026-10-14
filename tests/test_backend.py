from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

from peitho.api import create_app
from peitho.archive import search
from peitho.jobs import JobRunner
from peitho.store import Store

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


def client_for(store, runner=None):
    return TestClient(
        create_app(store, TOKEN, "test-launch", runner=runner),
        base_url="http://127.0.0.1",
        headers={"Authorization": f"Bearer {TOKEN}"},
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
