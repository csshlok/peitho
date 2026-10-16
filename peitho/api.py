from __future__ import annotations

import json
import os
import socket
import sqlite3
import sys
from contextlib import asynccontextmanager
from datetime import date
from hmac import compare_digest
from pathlib import Path
from threading import Thread
from typing import Annotated, Literal

import uvicorn
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .archive import creators, resolve_evidence
from .embeddings import ModelUnavailable
from .enrichment import Enrichment
from .instagram import POST_LIMIT
from .jobs import JobConflict, JobRunner, workspace_writer
from .questions import Questions
from .retrieval import Retrieval, Scope
from .review import ReviewConflict, Reviews
from .store import SCHEMA_VERSION, Store
from .tags import read_tags, replace_overrides
from .vetting_api import register_vetting

API_VERSION = 1


class ImportRequest(BaseModel):
    manifest: str = Field(min_length=1, max_length=4096)


class InstagramRequest(BaseModel, extra="forbid"):
    profile: str = Field(min_length=1, max_length=4096)
    limit: int = Field(default=12, ge=1, le=POST_LIMIT, strict=True)
    download_media: bool = Field(default=True, strict=True)


class InstagramCoverage(BaseModel):
    kind: Literal["instagram_public"]
    profile: str
    visible_links: int
    selected_posts: int
    collected_posts: int
    downloaded_media: int
    missing_media: int
    stop_reason: Literal["time_limit", "rate_limited"] | None


class ImportJob(BaseModel):
    id: str
    status: Literal[
        "queued", "running", "paused", "blocked", "completed", "failed", "cancelled"
    ]
    stage: Literal["fetch", "validate", "publish", "media"]
    creator: str | None
    total_posts: int
    published_posts: int
    media: dict[str, int]
    error_code: str | None
    error: str | None
    requested_action: str | None
    created_at: str
    updated_at: str
    source: InstagramCoverage | None = None


class Evidence(BaseModel):
    evidence_id: str
    post_id: str
    source_id: str
    creator: str
    published_on: str
    permalink: str
    post_type: str | None
    source_kind: Literal["caption", "transcript", "ocr", "disclosure"]
    text: str
    start_ms: int | None
    end_ms: int | None
    slide: int | None
    language: str | None
    confidence: float | None


class MatchingSpan(BaseModel):
    start_char: int
    end_char: int


class SearchEvidence(Evidence):
    matched_span: MatchingSpan | None = None


class MediaItem(BaseModel):
    id: int
    post_id: str
    kind: str
    slide: int | None
    status: str
    error_code: str | None
    error: str | None
    duration_ms: int | None
    language: str | None
    confidence: float | None
    engine: str | None
    digest: str | None


class TagEdits(BaseModel, extra="forbid"):
    add: list[str] = Field(default_factory=list, max_length=24)
    hide: list[str] = Field(default_factory=list, max_length=24)


class TagEvidence(BaseModel):
    evidence_id: str
    start_char: int
    end_char: int
    quote: str


class PostTag(BaseModel):
    id: str
    label: str
    kind: Literal["topic", "hashtag", "account", "custom"]
    provenance: Literal["automatic", "manual"]
    evidence: list[TagEvidence]


class PostTags(BaseModel):
    post_id: str
    status: Literal["pending", "ready", "insufficient_text"]
    tags: list[PostTag]
    hidden: list[str]


class RetrievalStatus(BaseModel):
    available: bool
    message: str | None
    tags_pending: int
    passages_pending: int
    vectors: int
    compressed_vectors: int


class MediaPage(BaseModel):
    items: list[MediaItem]
    next_after: int | None


class Creator(BaseModel):
    creator: str
    posts: int
    first_post: str
    last_post: str
    media: dict[str, dict[str, int]]


class CreatorPage(BaseModel):
    items: list[Creator]
    next_after: str | None


def api_error(
    status: int, code: str, message: str, *, retryable: bool = False
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "retryable": retryable}},
    )


def create_app(
    store: Store,
    token: str,
    launch_id: str,
    *,
    runner: JobRunner | None = None,
    enrichment: Enrichment | None = None,
    answer_model=None,
) -> FastAPI:
    if not (
        32 <= len(token) <= 512
        and token.isascii()
        and all(c.isalnum() or c in "-_" for c in token)
    ):
        raise ValueError(
            "PEITHO_API_TOKEN must be a URL-safe token of at least 32 characters"
        )
    runner = runner if runner is not None else JobRunner(store)
    derived = enrichment if enrichment is not None else Enrichment(store)
    retrieval = Retrieval(store, derived)
    questions = Questions(store, retrieval, answer_model)
    reviews = Reviews(store)

    @asynccontextmanager
    async def lifespan(_app):
        with workspace_writer(store):
            store.initialize()
            runner.start()
            try:
                derived.start()
                reviews.start()
                yield
            finally:
                try:
                    reviews.stop()
                finally:
                    try:
                        derived.stop()
                    finally:
                        runner.stop()

    def authenticate(authorization: Annotated[str | None, Header()] = None):
        if not authorization or not compare_digest(
            authorization.encode(), f"Bearer {token}".encode()
        ):
            raise HTTPException(
                status_code=401, detail="Missing or invalid local API token."
            )

    app = FastAPI(
        title="Peitho Backend",
        version=str(API_VERSION),
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])
    routes = APIRouter(prefix="/v1", dependencies=[Depends(authenticate)])

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_request: Request, error: StarletteHTTPException):
        return api_error(
            error.status_code,
            "unauthorized" if error.status_code == 401 else "request_failed",
            str(error.detail),
        )

    @app.exception_handler(RequestValidationError)
    async def request_error(_request: Request, error: RequestValidationError):
        first = error.errors()[0]
        return api_error(
            422,
            "invalid_request",
            ".".join(map(str, first["loc"])) + ": " + first["msg"],
        )

    @app.exception_handler(JobConflict)
    async def job_conflict(_request: Request, error: JobConflict):
        return api_error(409, "job_conflict", str(error))

    @app.exception_handler(ReviewConflict)
    async def review_conflict(_request: Request, error: ReviewConflict):
        return api_error(409, "review_conflict", str(error))

    @app.exception_handler(ModelUnavailable)
    async def embedding_error(_request: Request, error: ModelUnavailable):
        return api_error(503, "embedding_unavailable", str(error), retryable=True)

    @app.exception_handler(ValueError)
    async def value_error(_request: Request, error: ValueError):
        return api_error(422, "invalid_request", str(error))

    @app.exception_handler(LookupError)
    async def lookup_error(_request: Request, error: LookupError):
        return api_error(404, "not_found", str(error))

    @app.exception_handler(OSError)
    async def file_error(_request: Request, _error: OSError):
        return api_error(
            422,
            "file_unavailable",
            "The requested local file could not be accessed.",
            retryable=True,
        )

    @app.exception_handler(sqlite3.Error)
    async def archive_error(_request: Request, _error: sqlite3.Error):
        return api_error(
            503,
            "archive_unavailable",
            "The local archive could not be accessed.",
            retryable=True,
        )

    @app.get("/health")
    def health():
        return {"service": "peitho", "alive": True}

    @routes.get("/system/identity")
    def identity():
        return {
            "service": "peitho",
            "api_version": API_VERSION,
            "schema_version": SCHEMA_VERSION,
            "sqlite_version": sqlite3.sqlite_version,
            "launch_id": launch_id,
            "archive_ready": True,
            "pid": os.getpid(),
        }

    @routes.get("/openapi.json")
    def openapi():
        return app.openapi()

    @routes.get("/models")
    def models():
        return runner.media.capabilities()

    @routes.post(
        "/imports",
        status_code=202,
        response_model=ImportJob,
        response_model_exclude_unset=True,
    )
    def new_import(body: ImportRequest):
        manifest = Path(body.manifest)
        if not manifest.is_absolute():
            raise ValueError("manifest must be an absolute local path")
        return runner.status(runner.queue(manifest))

    @routes.post(
        "/imports/instagram",
        status_code=202,
        response_model=ImportJob,
        response_model_exclude_unset=True,
    )
    def instagram_import(body: InstagramRequest):
        return runner.status(
            runner.queue_instagram(
                body.profile, body.limit, download_media=body.download_media
            )
        )

    @routes.get(
        "/jobs/{job_id}", response_model=ImportJob, response_model_exclude_unset=True
    )
    def job_status(job_id: str):
        return runner.status(job_id)

    @routes.post(
        "/jobs/{job_id}/{action}",
        response_model=ImportJob,
        response_model_exclude_unset=True,
    )
    def job_action(job_id: str, action: Literal["pause", "resume", "cancel"]):
        return runner.change(job_id, action)

    @routes.get("/jobs/{job_id}/media", response_model=MediaPage)
    def job_media(
        job_id: str,
        after: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ):
        rows = runner.list_media(job_id, after, limit + 1)
        return {
            "items": rows[:limit],
            "next_after": rows[limit - 1]["id"] if len(rows) > limit else None,
        }

    @routes.get(
        "/search",
        response_model=list[SearchEvidence],
        response_model_exclude_unset=True,
    )
    def find(
        q: Annotated[str, Query(max_length=500)] = "",
        creator: Annotated[str | None, Query(max_length=31)] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 10,
        source_kind: Literal["caption", "transcript", "ocr", "disclosure"]
        | None = None,
        mode: Literal["keyword", "semantic", "hybrid"] = "keyword",
        tag: Annotated[str | None, Query(max_length=136)] = None,
        start: date | None = None,
        end: date | None = None,
        post_type: Annotated[str | None, Query(max_length=64)] = None,
        language: Annotated[str | None, Query(max_length=35)] = None,
    ):
        scope = Scope(
            creator=creator,
            source_kind=source_kind,
            tag=tag,
            start=start,
            end=end,
            post_type=post_type,
            language=language,
        )
        return retrieval.find(q, mode=mode, scope=scope, limit=limit)

    @routes.get("/retrieval/status", response_model=RetrievalStatus)
    def retrieval_status():
        return derived.status()

    @routes.get("/posts/{post_id}/tags", response_model=PostTags)
    def post_tags(post_id: str):
        return read_tags(store, post_id)

    @routes.put("/posts/{post_id}/tags", response_model=PostTags)
    def edit_post_tags(post_id: str, body: TagEdits):
        return replace_overrides(store, post_id, body.add, body.hide)

    @routes.get("/evidence/{evidence_id}", response_model=Evidence)
    def evidence(evidence_id: str):
        return resolve_evidence(store, evidence_id)

    @routes.get("/creators", response_model=CreatorPage)
    def creator_list(
        after: Annotated[str, Query(max_length=30)] = "",
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ):
        rows = creators(store, after, limit + 1)
        return {
            "items": rows[:limit],
            "next_after": rows[limit - 1]["creator"] if len(rows) > limit else None,
        }

    register_vetting(routes, questions, reviews)
    app.include_router(routes)
    return app


def serve(store: Store, token: str, launch_id: str, *, parent_pipe: bool) -> None:
    class Sidecar(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started:
                print(
                    json.dumps(
                        {
                            "event": "ready",
                            "service": "peitho",
                            "api_version": API_VERSION,
                            "launch_id": launch_id,
                            "port": listener.getsockname()[1],
                            "pid": os.getpid(),
                        }
                    ),
                    flush=True,
                )

    app = create_app(store, token, launch_id)
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        log_level="warning",
        access_log=False,
        proxy_headers=False,
        lifespan="on",
    )
    server = Sidecar(config)

    def watch_parent():
        sys.stdin.readline()
        server.should_exit = True

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(128)
        if parent_pipe:
            Thread(target=watch_parent, daemon=True, name="peitho-parent").start()
        server.run(sockets=[listener])
    if not server.started:
        raise RuntimeError("Peitho sidecar failed to start")
