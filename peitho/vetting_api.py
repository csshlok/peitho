from datetime import date
from typing import Annotated, Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from .questions import Questions
from .review import Brand, Profile, ProfileUpdate, ReviewAction, Reviews, Status, Tier

Cursor = Annotated[int, Query(ge=0, le=2**63 - 1)]
Limit = Annotated[int, Query(ge=1, le=100)]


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
    related: list[Citation]


class BrandProfile(BaseModel):
    id: str
    version: int
    brand: Brand
    category: str
    competitors: list[Brand]


class BrandProfileProgress(BrandProfile):
    posts_pending: int


class ProfilePage(BaseModel):
    items: list[BrandProfile]
    next_after: int | None


class FindingBrand(BaseModel):
    key: str
    name: str | None
    role: Literal["brand", "competitor", "unassigned"]


class FindingCitation(Citation):
    signal: str | None


class FindingSnapshot(BaseModel):
    post_id: str
    creator: str
    published_on: str
    permalink: str
    brand: FindingBrand
    tier: Tier
    evidence: list[FindingCitation]
    detector_version: int


class RecentReview(BaseModel):
    id: int
    version: int
    action: Literal["approve", "dismiss", "edit"]
    note: str


class Finding(FindingSnapshot):
    id: str
    profile_id: str
    version: int
    active: bool
    fresh: bool
    status: Status
    effective_tier: Tier
    review: RecentReview | None


class FindingPage(BaseModel):
    items: list[Finding]
    next_after: int | None


class FindingSummary(BaseModel):
    counts: dict[Tier, int]
    latest_disclosed: Finding | None
    latest_possible: Finding | None
    posts_pending: int


class ReviewEvent(BaseModel):
    id: int
    finding_version: int
    action: Literal["approve", "dismiss", "edit"]
    note: str
    effective_tier: Tier
    created_at: str
    snapshot: FindingSnapshot


class ReviewPage(BaseModel):
    items: list[ReviewEvent]
    next_after: int | None


def register_vetting(routes: APIRouter, questions: Questions, reviews: Reviews):
    @routes.post("/creators/{creator}/ask", response_model=Answer)
    def ask(creator: str, body: QuestionRequest):
        return questions.ask(creator, body.question, body.start, body.end)

    @routes.post("/brand-profiles", status_code=201, response_model=BrandProfile)
    def create_profile(body: Profile):
        return reviews.save_profile(body)

    @routes.get("/brand-profiles", response_model=ProfilePage)
    def profiles(after: Cursor = 0, limit: Limit = 50):
        return reviews.profiles(after, limit)

    @routes.get("/brand-profiles/{profile_id}", response_model=BrandProfileProgress)
    def profile(profile_id: str):
        return reviews.profile(profile_id)

    @routes.put("/brand-profiles/{profile_id}", response_model=BrandProfile)
    def update_profile(profile_id: str, body: ProfileUpdate):
        return reviews.save_profile(body, profile_id)

    @routes.get("/findings", response_model=FindingPage)
    def findings(
        profile_id: str,
        creator: str | None = None,
        after: Cursor = 0,
        limit: Limit = 50,
        tier: Tier | None = None,
        status: Status | None = None,
        include_inactive: bool = False,
        start: date | None = None,
        end: date | None = None,
    ):
        return reviews.list(
            profile_id,
            creator,
            after,
            limit,
            tier,
            status,
            include_inactive,
            start=start,
            end=end,
        )

    @routes.get("/findings/summary", response_model=FindingSummary)
    def summary(profile_id: str, creator: str):
        return reviews.summary(profile_id, creator)

    @routes.get("/findings/{finding_id}", response_model=Finding)
    def finding(finding_id: str):
        return reviews.finding(finding_id)

    @routes.post("/findings/{finding_id}/reviews", response_model=Finding)
    def review(finding_id: str, body: ReviewAction):
        return reviews.perform(finding_id, body)

    @routes.get("/findings/{finding_id}/reviews", response_model=ReviewPage)
    def review_history(finding_id: str, after: Cursor = 0, limit: Limit = 50):
        return reviews.history(finding_id, after, limit)
