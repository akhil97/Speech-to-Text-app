from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class Credentials(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


class SegmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    seq: int
    start_ms: int
    end_ms: int
    text_original: str
    text_current: str
    language: str | None
    speaker: str | None = None


class TranscriptSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    title: str
    source: str
    engine: str | None
    languages: str | None
    duration_ms: int | None
    is_edited: bool
    snippet: str = ""
    created_at: datetime
    updated_at: datetime
    deleted_at: datetime | None = None


class TranscriptDetail(TranscriptSummary):
    full_text: str
    segments: list[SegmentOut] = []


class TranscriptCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = ""
    source: str = "manual"


class TranscriptPatch(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    text: str | None = None
    # per-segment edits: {segment_id: new_text}
    segments: dict[int, str] | None = None


class Page(BaseModel):
    items: list[TranscriptSummary]
    total: int
    page: int
    size: int
