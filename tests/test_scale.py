from __future__ import annotations

import json
import math
import os
import secrets
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from queue import Queue
from threading import Thread

import httpx
import psutil


@contextmanager
def sidecar(database):
    token = secrets.token_urlsafe(32)
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "peitho",
            "--db",
            str(database),
            "serve",
            "--parent-pipe",
        ],
        env={**os.environ, "PEITHO_API_TOKEN": token},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    addresses = Queue()
    Thread(target=lambda: addresses.put(process.stdout.readline()), daemon=True).start()
    try:
        ready = json.loads(addresses.get(timeout=15))
        with httpx.Client(
            base_url=f"http://127.0.0.1:{ready['port']}",
            headers={"Authorization": f"Bearer {token}"},
            timeout=5,
        ) as client:
            identity = client.get("/v1/system/identity").json()
            assert identity["launch_id"] == ready["launch_id"]
            assert identity["pid"] == ready["pid"]
            yield psutil.Process(identity["pid"]), client
    finally:
        if process.poll() is None:
            process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        process.stdout.close()
        if not process.stdin.closed:
            process.stdin.close()


def write_large_manifest(manifest, count):
    with manifest.open("w", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"creator": "load_archive", "schema_version": 1}) + "\n"
        )
        for index in range(count):
            handle.write(
                json.dumps(
                    {
                        "id": f"load-{index:05d}",
                        "published_on": "2024-11-20",
                        "permalink": f"https://example.invalid/{index}",
                        "caption": f"Archive record {index} with a varied caption about skincare and travel."
                        + (" Glacial landmark." if index in {0, count - 1} else ""),
                        "transcript": [
                            {
                                "start_ms": 1500,
                                "end_ms": 3100,
                                "text": f"A transcript about archive entry {index}.",
                            }
                        ],
                    }
                )
                + "\n"
            )


def wait_completed(client, job_id, observe=None):
    stop = time.monotonic() + 40
    while time.monotonic() < stop:
        status = client.get(f"/v1/jobs/{job_id}").json()
        if status["status"] != "queued" and status["status"] != "running":
            assert status["status"] == "completed", status
            return status
        if observe:
            observe(status)
        time.sleep(0.015)
    raise AssertionError(f"Timed out waiting for large archive: {status}")


def measure_search(client, timings):
    queries = (
        {"q": "glacial landmark"},
        {"q": "archive record", "creator": "load_archive"},
        {"q": "skincare"},
    )
    start = time.perf_counter()
    response = client.get("/v1/search", params=queries[len(timings) % len(queries)])
    timings.append((time.perf_counter() - start) * 1000)
    response.raise_for_status()
    hits = response.json()
    assert hits and all(hit["creator"] == "load_archive" for hit in hits)
    return hits


def test_large_import_search_and_forced_restart(tmp_path: Path):
    archive = tmp_path / "archive.sqlite3"
    bundle = tmp_path / "large.jsonl"
    total = 10_000
    write_large_manifest(bundle, total)
    timings = []
    first_hit_seconds = None
    max_rss = 0
    published_at_kill = None
    began = time.perf_counter()
    with sidecar(archive) as (process, client):
        baseline = process.memory_info().rss
        job = client.post("/v1/imports", json={"manifest": str(bundle)}).json()["id"]
        stop = time.monotonic() + 30
        while time.monotonic() < stop:
            progress = client.get(f"/v1/jobs/{job}").json()
            max_rss = max(max_rss, process.memory_info().rss)
            if progress["published_posts"]:
                hits = measure_search(client, timings)
                if first_hit_seconds is None:
                    assert hits[0]["source_id"] == "load-00000"
                    first_hit_seconds = time.perf_counter() - began
                after_search = client.get(f"/v1/jobs/{job}").json()
                if after_search["published_posts"] >= 512 and len(timings) >= 5:
                    assert (
                        after_search["status"] == "running"
                        and after_search["published_posts"] < total
                    )
                    published_at_kill = after_search["published_posts"]
                    process.kill()
                    process.wait(timeout=10)
                    break
            time.sleep(0.004)
        assert published_at_kill is not None, progress
    with sidecar(archive) as (process, client):
        max_rss = max(max_rss, process.memory_info().rss)
        last_sample = published_at_kill

        def observe(progress):
            nonlocal max_rss, last_sample
            max_rss = max(max_rss, process.memory_info().rss)
            if progress["published_posts"] >= last_sample + 512:
                measure_search(client, timings)
                last_sample = progress["published_posts"]

        completed = wait_completed(client, job, observe)
        elapsed = time.perf_counter() - began
        assert completed["published_posts"] == total
        first = client.get("/v1/search", params={"q": "glacial landmark"}).json()
        assert {hit["source_id"] for hit in first} == {"load-00000", "load-09999"}
        repeat = client.post("/v1/imports", json={"manifest": str(bundle)}).json()["id"]
        assert wait_completed(client, repeat)["published_posts"] == total
        repeat_hits = client.get("/v1/search", params={"q": "glacial landmark"}).json()
        assert repeat_hits == first
        max_rss = max(max_rss, process.memory_info().rss)
    with sqlite3.connect(archive) as connection:
        assert connection.execute("SELECT COUNT(*) FROM posts").fetchone()[0] == total
        assert (
            connection.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
            == total * 2
        )
        assert connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    connection.close()
    ordered = sorted(timings)
    p95 = ordered[math.ceil(len(ordered) * 0.95) - 1]
    print(
        f"archive_scale posts={total} killed_after={published_at_kill} wall_with_restart_s={elapsed:.2f} "
        f"first_search_s={first_hit_seconds:.2f} "
        f"live_queries={len(timings)} search_p95_ms={p95:.1f} "
        f"observed_rss_peak_mib={max_rss / 1024**2:.1f} rss_growth_mib={(max_rss - baseline) / 1024**2:.1f}"
    )
