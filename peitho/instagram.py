"""Collect the posts exposed by an anonymous Instagram profile page."""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime
from html.parser import HTMLParser
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import ValidationError

from .manifest import Header, Post, creator_handle
from .media import MediaInterrupted

ORIGIN = "https://www.instagram.com"
HOSTS = {"instagram.com", "www.instagram.com"}
RESERVED = {
    "accounts",
    "about",
    "challenge",
    "direct",
    "explore",
    "graphql",
    "p",
    "reel",
    "reels",
    "share",
    "stories",
    "tv",
    "web",
}
HANDLE = r"[A-Za-z0-9_.]{1,30}"
LINK = re.compile(
    rf"/(?:(?P<owner>{HANDLE})/)?(?P<kind>p|reel|tv)/(?P<code>[A-Za-z0-9_-]{{5,64}})/?"
)
PAGE_LIMIT = 4 * 1024 * 1024
POST_LIMIT = 30
FILE_LIMIT = 64 * 1024 * 1024
JOB_MEDIA_LIMIT = 256 * 1024 * 1024
IMAGE_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
VIDEO_TYPES = {"video/mp4": ".mp4"}


class InstagramError(Exception):
    def __init__(self, code, message, *, retryable=False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


def https_host(url):
    if (
        not isinstance(url, str)
        or len(url) > 4096
        or any(char.isspace() or ord(char) < 32 for char in url)
    ):
        return None
    try:
        address = urlsplit(url)
        if (
            address.scheme == "https"
            and address.netloc.lower() == address.hostname
            and address.port is None
        ):
            return address.hostname
    except ValueError:
        pass
    return None


def profile_handle(url):
    if https_host(url) not in HOSTS:
        raise ValueError("Enter an HTTPS Instagram profile link.")
    path = urlsplit(url).path
    if not re.fullmatch(rf"/{HANDLE}/?", path):
        raise ValueError("Enter an Instagram profile link with one username.")
    handle = creator_handle(path.strip("/"))
    if handle in RESERVED or not re.search(r"[a-z0-9_]", handle):
        raise ValueError("Enter an Instagram profile link with one username.")
    return handle


def media_host(url):
    host = https_host(url)
    return bool(host and host.endswith((".cdninstagram.com", ".fbcdn.net")))


def public_page(url):
    if https_host(url) not in HOSTS:
        return False
    path = urlsplit(url).path
    if LINK.fullmatch(path):
        return True
    try:
        profile_handle(url)
    except ValueError:
        return False
    return True
