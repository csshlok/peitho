from datetime import date
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from .questions import Questions


class QuestionRequest(BaseModel, extra="forbid"):
    question: str = Field(min_length=1, max_length=500)
    start: date | None = None
    end: date | None = None


class Citation(BaseModel):
    evidence_id: str
    post_id: str
    source_id: str
    creator: str
    published_on: str
    permalink: str
    post_type: str | None
    source_kind: Literal["caption", "transcript", "ocr", "disclosure"]
    start_ms: int | None
    end_ms: int | None
    slide: int | None
    language: str | None
    confidence: float | None
    start_char: int
    end_char: int
    quote: str


class Coverage(BaseModel):
    posts: int
    first_post: str | None
    last_post: str | None
    searchable_posts: int
    caption_posts: int
    transcript_posts: int
    ocr_posts: int
    media: dict[str, dict[str, int]]
    open_imports: int
    complete: bool


class Claim(BaseModel):
    text: str
    evidence_ids: list[str]


class Answer(BaseModel):
    creator: str
    question: str
    status: Literal["supported", "no_match", "insufficient_coverage"]
    summary: str
    method: Literal["extractive", "model_selected"]
    coverage: Coverage
    claims: list[Claim]
    citations: list[Citation]


def register_vetting(routes: APIRouter, questions: Questions):
    @routes.post("/creators/{creator}/ask", response_model=Answer)
    def ask(creator: str, body: QuestionRequest):
        return questions.ask(creator, body.question, body.start, body.end)
