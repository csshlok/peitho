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
