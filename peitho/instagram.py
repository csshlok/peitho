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


class PublicRedirects(HTTPRedirectHandler):
    max_redirections = 3

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check = media_host if media_host(req.full_url) else public_page
        if not check(newurl):
            fp.close()
            raise InstagramError(
                "instagram_unavailable",
                "Instagram did not return an anonymously accessible page or media file.",
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class PublicInstagram:
    def __init__(self):
        self.opener = build_opener(PublicRedirects())

    def open(self, url, accept):
        try:
            return self.opener.open(
                Request(url, headers={"Accept": accept, "User-Agent": "Peitho/0.1"}),
                timeout=10,
            )
        except HTTPError as error:
            error.close()
            if error.code == 429:
                raise InstagramError(
                    "instagram_rate_limited",
                    "Instagram is rate limiting requests. Resume later.",
                    retryable=True,
                ) from error
            if error.code in (401, 403, 404):
                raise InstagramError(
                    "instagram_unavailable",
                    "The Instagram page or media is unavailable without signing in.",
                ) from error
            raise InstagramError(
                "instagram_http_error",
                "Instagram did not return the requested content.",
                retryable=error.code >= 500,
            ) from error
        except (URLError, TimeoutError, OSError) as error:
            raise InstagramError(
                "instagram_network_error",
                "The public Instagram request could not be completed.",
                retryable=True,
            ) from error

    def page(self, url, interrupted):
        if not public_page(url):
            raise ValueError("Invalid public Instagram page URL.")
        self.check(interrupted)
        with self.open(url, "text/html") as response:
            chunks = bytearray()
            try:
                while chunk := response.read(128 * 1024):
                    self.check(interrupted)
                    chunks.extend(chunk)
                    if len(chunks) > PAGE_LIMIT:
                        raise InstagramError(
                            "instagram_page_limit",
                            "The public Instagram page exceeds the import limit.",
                        )
            except (OSError, IncompleteRead) as error:
                raise InstagramError(
                    "instagram_network_error",
                    "The public Instagram page could not be read.",
                    retryable=True,
                ) from error
        return chunks.decode("utf-8", "replace")

    def download(self, url, stem, kind, budget, interrupted):
        if not media_host(url) or budget <= 0:
            return None, 0
        self.check(interrupted)
        content_types = VIDEO_TYPES if kind == "video" else IMAGE_TYPES
        limit = min(FILE_LIMIT, budget)
        partial = stem.with_suffix(".part")
        try:
            with self.open(
                url, "video/mp4" if kind == "video" else "image/*"
            ) as response:
                suffix = content_types.get(response.headers.get_content_type())
                length = response.headers.get("Content-Length", "")
                if suffix is None or (length.isdecimal() and int(length) > limit):
                    return None, 0
                target = stem.with_suffix(suffix)
                size = 0
                with partial.open("wb") as out:
                    while True:
                        try:
                            chunk = response.read(256 * 1024)
                        except (OSError, IncompleteRead):
                            return None, 0
                        if not chunk:
                            break
                        self.check(interrupted)
                        size += len(chunk)
                        if size > limit:
                            return None, 0
                        out.write(chunk)
                if not size or (length.isdecimal() and size != int(length)):
                    return None, 0
                partial.replace(target)
                return target.name, size
        except InstagramError as error:
            if error.code == "instagram_rate_limited":
                raise
            return None, 0
        finally:
            partial.unlink(missing_ok=True)

    @staticmethod
    def check(interrupted):
        if interrupted():
            raise MediaInterrupted


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.in_script = False
        self.links = []
        self.payloads = []
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.in_script = True
        elif tag == "a" and (href := dict(attrs).get("href")):
            self.links.append(href)

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_script = False

    def handle_data(self, data):
        if self.in_script and data.lstrip().startswith(("{", "[")):
            try:
                self.payloads.append(json.loads(data))
            except (ValueError, RecursionError):
                pass

    def posts(self, handle):
        links = {}
        for href in self.links:
            try:
                url = urljoin(ORIGIN, href)
            except ValueError:
                continue
            if https_host(url) not in HOSTS:
                continue
            post = LINK.fullmatch(urlsplit(url).path)
            if post and (post["owner"] is None or post["owner"].lower() == handle):
                links.setdefault(post["code"], post["kind"])
        return links

    def post(self, code, handle):
        stack = list(self.payloads)
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                if item.get("code") == code and "taken_at" in item:
                    owner = item.get("user")
                    username = (
                        owner.get("username") if isinstance(owner, dict) else None
                    )
                    if (
                        isinstance(username, str)
                        and username.lower() == handle
                        and owner.get("is_private") is not True
                    ):
                        return item
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
        return None


def attachments(node):
    if node.get("media_type") == 8:
        children = node.get("carousel_media")
        return (
            [
                media_item(child, index)
                for index, child in enumerate(children[:30], 1)
                if isinstance(child, dict)
            ]
            if isinstance(children, list)
            else []
        )
    return [media_item(node, None)]


def media_item(node, slide):
    kind = "video" if node.get("media_type") == 2 else "image"
    if kind == "video":
        candidates = node.get("video_versions")
    else:
        images = node.get("image_versions2")
        candidates = images.get("candidates") if isinstance(images, dict) else None
    url = (
        next(
            (
                item["url"]
                for item in candidates
                if isinstance(item, dict) and media_host(item.get("url"))
            ),
            None,
        )
        if isinstance(candidates, list)
        else None
    )
    return kind, slide, url


def normalize_post(node, kind, code):
    taken = node.get("taken_at")
    if (
        type(taken) is not int
        or taken <= 0
        or not isinstance(node.get("caption"), (dict, type(None)))
        or "caption" not in node
    ):
        return None
    try:
        published = datetime.fromtimestamp(taken, UTC).date()
    except (ValueError, OverflowError, OSError):
        return None
    caption = (node["caption"] or {}).get("text", "")
    if not isinstance(caption, str):
        return None
    media_type = node.get("media_type")
    if type(media_type) is not int:
        return None
    post_type = {
        1: "image",
        2: "reel" if kind == "reel" else "video",
        8: "carousel",
    }.get(media_type)
    if post_type is None:
        return None
    try:
        return Post(
            id=code,
            published_on=published,
            permalink=f"{ORIGIN}/{kind}/{code}/",
            post_type=post_type,
            caption=caption,
            paid_partnership=node.get("is_paid_partnership") is True,
        )
    except ValidationError:
        return None


def collect(client, handle, folder, limit, download_media, interrupted):
    """Stage a bounded public-page snapshot for the existing manifest processor."""
    manifest = folder / "profile.jsonl"
    summary = folder / "coverage.json"
    if manifest.is_file():
        return json.loads(summary.read_text(encoding="utf-8"))
    for staged in folder.iterdir():
        if staged.is_file() or staged.is_symlink():
            staged.unlink()
    deadline = time.monotonic() + 180
    links = Page(client.page(f"{ORIGIN}/{handle}/", interrupted)).posts(handle)
    if not links:
        raise InstagramError(
            "instagram_no_visible_posts",
            "The public profile page exposed no post links. The account may be empty or unavailable.",
        )
    posts = []
    downloaded = missing = 0
    budget = JOB_MEDIA_LIMIT
    stop_reason = None
    for code, kind in list(links.items())[:limit]:
        if time.monotonic() >= deadline:
            stop_reason = "time_limit"
            break
        try:
            page = Page(client.page(f"{ORIGIN}/{kind}/{code}/", interrupted))
        except InstagramError as error:
            if error.code == "instagram_rate_limited":
                if not posts:
                    raise
                stop_reason = "rate_limited"
                break
            if error.code != "instagram_unavailable" and not posts:
                raise
            continue
        if (node := page.post(code, handle)) is None or (
            post := normalize_post(node, kind, code)
        ) is None:
            continue
        items = []
        for media_kind, slide, url in attachments(node):
            path = None
            if (
                download_media
                and url
                and not stop_reason
                and time.monotonic() < deadline
            ):
                try:
                    path, size = client.download(
                        url,
                        folder / f"{code}-{slide or 0}",
                        media_kind,
                        budget,
                        interrupted,
                    )
                except InstagramError as error:
                    if error.code != "instagram_rate_limited":
                        raise
                    stop_reason = "rate_limited"
                else:
                    budget -= size
            downloaded += bool(path)
            missing += not path
            items.append({"kind": media_kind, "slide": slide, "path": path})
        posts.append(Post.model_validate({**post.model_dump(), "media": items}))
        if stop_reason:
            break
    if not posts:
        raise InstagramError(
            "instagram_no_public_metadata",
            "The visible links did not expose dated posts owned by the selected profile.",
        )
    stats = {
        "kind": "instagram_public",
        "profile": f"{ORIGIN}/{handle}/",
        "visible_links": len(links),
        "selected_posts": min(limit, len(links)),
        "collected_posts": len(posts),
        "downloaded_media": downloaded,
        "missing_media": missing,
        "stop_reason": stop_reason,
    }
    pending = manifest.with_suffix(".part")
    with pending.open("w", encoding="utf-8", newline="\n") as output:
        output.write(Header(creator=handle).model_dump_json() + "\n")
        for post in posts:
            output.write(post.model_dump_json() + "\n")
    summary.write_text(json.dumps(stats), encoding="utf-8")
    pending.replace(manifest)
    return stats
