import io
import json
import sqlite3
from urllib.request import Request

import pytest
from test_backend import ControlledMedia, client_for, wait_job

from peitho.archive import run_import
from peitho.enrichment import Enrichment
from peitho.instagram import ORIGIN, InstagramError, PublicRedirects, profile_handle
from peitho.jobs import JobRunner
from peitho.retrieval_schema import RETRIEVAL_SCHEMA
from peitho.review_schema import REVIEW_SCHEMA
from peitho.store import SCHEMA, Store

PROFILE = "https://instagram.com/Demo/?igsh=discarded"
PROFILE_PAGE = """
    <a href="/demo/reel/Reel_a/">Reel</a><a href="/demo/p/Image_b/">Image</a>
    <a href="/p/Image_b/">Duplicate</a><a href="/unrelated/p/Skip_me/">Other profile</a>
    <a href="https://example.invalid/p/Blocked_a/">Off-site</a>
    <a href="/p/Wrong_owner/">Unscoped result</a>
"""
IMAGE_CDN = "https://scontent.cdninstagram.com/image.jpg"
VIDEO_CDN = "https://scontent.fbcdn.net/video.mp4"


def document(code, kind, **values):
    obj = {
        "code": code,
        "user": {"username": "demo", "is_private": False},
        "taken_at": 1_700_000_000,
        "media_type": kind,
        "caption": {"text": f"Demo caption {code}."},
        **values,
    }
    payload = {
        "require": [
            [
                "hydrate",
                [],
                [
                    [
                        {
                            "result": {
                                "data": {
                                    "xig_polaris_media": {
                                        "if_not_gated_logged_out": obj
                                    }
                                }
                            }
                        }
                    ]
                ],
            ]
        ]
    }
    return f'<script type="application/json">{json.dumps(payload)}</script>'


class FakeInstagram:
    def __init__(self):
        image = {"image_versions2": {"candidates": [{"url": IMAGE_CDN}]}}
        self.pages = {
            f"{ORIGIN}/demo/": PROFILE_PAGE,
            f"{ORIGIN}/reel/Reel_a/": document(
                "Reel_a",
                2,
                video_versions=[{"url": VIDEO_CDN}],
                is_paid_partnership=True,
            ),
            f"{ORIGIN}/p/Image_b/": document(
                "Image_b",
                8,
                carousel_media=[{"media_type": 1, **image}, {"media_type": 2}],
            ),
            f"{ORIGIN}/p/Wrong_owner/": document(
                "Wrong_owner", 1, user={"username": "unrelated"}, **image
            ),
        }
        self.requests = []
        self.files = []

    def page(self, url, interrupted):
        self.requests.append(url)
        content = self.pages[url]
        if isinstance(content, Exception):
            raise content
        return content

    def download(self, url, stem, kind, budget, interrupted):
        self.files.append(url)
        target = stem.with_suffix(".mp4" if kind == "video" else ".jpg")
        data = (
            b"caption evidence from video" if kind == "video" else b"letters on slide"
        )
        target.write_bytes(data)
        return target.name, len(data)


@pytest.mark.parametrize(
    "url",
    [
        "http://instagram.com/demo/",
        "https://ig.me/demo/",
        "https://instagram.com.example.org/demo/",
        "https://instagram.com@localhost/demo/",
        "https://www.instagram.com:443/demo/",
        "https://instagram.com/p/Reel_a/",
        "https://instagram.com/accounts/",
        "https://instagram.com//demo",
        "https://instagram.com/%2e%2e/",
        "https://instagram.com/../",
    ],
)
def test_instagram_requires_a_profile_url(url):
    with pytest.raises(ValueError):
        profile_handle(url)


def test_redirect_guard_keeps_network_bound_to_public_pages_and_cdn():
    redirect = PublicRedirects()
    for source, target in [
        (f"{ORIGIN}/demo/", "https://example.invalid/demo/"),
        (f"{ORIGIN}/demo/", f"{ORIGIN}/accounts/login/?next=/demo/"),
        (VIDEO_CDN, f"{ORIGIN}/demo/"),
        (IMAGE_CDN, "https://127.0.0.1/"),
    ]:
        with pytest.raises(InstagramError, match="anonymously accessible"):
            redirect.redirect_request(
                Request(source), io.BytesIO(), 302, "", {}, target
            )


def queue(client, **fields):
    response = client.post("/v1/imports/instagram", json={"profile": PROFILE, **fields})
    assert response.status_code == 202, response.text
    return response.json()["id"]


def test_instagram_pipeline_imports_owned_posts_and_keeps_citations_after_repeat(
    tmp_path,
):
    store = Store(tmp_path / "archive.sqlite3")
    transport = FakeInstagram()
    media = ControlledMedia()
    media.allow.set()
    with client_for(
        store, JobRunner(store, media, instagram=transport), Enrichment(store)
    ) as client:
        assert (
            client.post(
                "/v1/imports/instagram",
                json={"profile": PROFILE},
                headers={"Authorization": ""},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/v1/imports/instagram", json={"profile": PROFILE, "limit": 31}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/imports/instagram", json={"profile": "https://localhost/demo/"}
            ).status_code
            == 422
        )
        job = queue(client)
        status = wait_job(client, job)
        assert status["status"] == "completed", status
        assert status["published_posts"] == 2
        assert status["source"] == {
            "kind": "instagram_public",
            "profile": f"{ORIGIN}/demo/",
            "visible_links": 3,
            "selected_posts": 3,
            "collected_posts": 2,
            "downloaded_media": 2,
            "missing_media": 1,
            "stop_reason": None,
        }
        assert transport.files == [VIDEO_CDN, IMAGE_CDN]
        queries = [
            {"q": "Demo caption Reel", "source_kind": "caption"},
            {"q": "letters on slide", "source_kind": "ocr"},
            {"q": "evidence from video", "source_kind": "transcript"},
            {"q": "paid partnership", "source_kind": "disclosure"},
        ]
        citations = []
        for params in queries:
            rows = client.get("/v1/search", params={**params, "creator": "demo"}).json()
            assert len(rows) == 1, (params, rows)
            (evidence,) = rows
            assert (
                client.get(f"/v1/evidence/{evidence['evidence_id']}").json() == evidence
            )
            citations.append(evidence)
        assert citations[1]["slide"] == 1
        assert (
            citations[2]["start_ms"] == 100
            and citations[2]["permalink"] == f"{ORIGIN}/reel/Reel_a/"
        )
        assert "unavailable" in status["media"]
        again = wait_job(client, queue(client))
        assert again["published_posts"] == 2
        assert client.get("/v1/creators").json()["items"][0]["posts"] == 2
        assert all(
            client.get(f"/v1/evidence/{row['evidence_id']}").json() == row
            for row in citations
        )
    JobRunner(store).cleanup()
    assert not (store.work / f"instagram-{job}").exists()


def test_rate_limited_import_is_resumable_and_honors_captions_only(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    transport = FakeInstagram()
    transport.pages[f"{ORIGIN}/demo/"] = InstagramError(
        "instagram_rate_limited", "Resume later.", retryable=True
    )
    with client_for(store, JobRunner(store, instagram=transport)) as client:
        job = queue(client, limit=1, download_media=False)
        first = wait_job(client, job)
        assert (first["status"], first["stage"], first["error_code"]) == (
            "blocked",
            "fetch",
            "instagram_rate_limited",
        )
        transport.pages[f"{ORIGIN}/demo/"] = PROFILE_PAGE
        assert client.post(f"/v1/jobs/{job}/resume").status_code == 200
        result = wait_job(client, job, desired={"completed", "failed"})
        assert result["status"] == "completed"
        assert (
            result["source"]["selected_posts"]
            == result["source"]["collected_posts"]
            == 1
        )
        assert result["source"]["downloaded_media"] == 0 and transport.files == []


def test_public_profile_without_posts_returns_a_clear_error(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    transport = FakeInstagram()
    transport.pages[f"{ORIGIN}/demo/"] = '<a href="/accounts/login/">Log in</a>'
    with client_for(store, JobRunner(store, instagram=transport)) as client:
        job = wait_job(client, queue(client))
        assert (
            job["status"] == "failed"
            and job["error_code"] == "instagram_no_visible_posts"
        )
        assert client.get("/v1/creators").json()["items"] == []


def test_restart_resumes_from_the_frozen_public_bundle(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    store.initialize()
    first = FakeInstagram()
    runner = JobRunner(store, instagram=first)
    job = runner.queue_instagram(PROFILE, limit=1, download_media=False)
    assert runner.step() and runner.status(job)["stage"] == "validate"
    second = FakeInstagram()
    restarted = JobRunner(store, instagram=second)
    restarted.recover()
    result = run_import(restarted, job)
    assert result["status"] == "completed" and result["published_posts"] == 1
    assert second.requests == []
    assert not (store.work / f"instagram-{job}").exists()


def test_upgrade_from_version_three_preserves_job_status(tmp_path):
    store = Store(tmp_path / "archive.sqlite3")
    with store.connect() as db:
        db.executescript(
            SCHEMA + RETRIEVAL_SCHEMA + REVIEW_SCHEMA + "PRAGMA user_version=3;"
        )
        db.execute(
            "INSERT INTO jobs(id,manifest,created_at,updated_at) VALUES('legacy','saved.json','old','old')"
        )
    assert JobRunner(store).status("legacy")["status"] == "queued"
    store.initialize()
    assert JobRunner(store).status("legacy")["status"] == "queued"
    with sqlite3.connect(next(tmp_path.glob("archive.sqlite3.v3-*.bak"))) as backup:
        assert backup.execute("PRAGMA user_version").fetchone()[0] == 3
