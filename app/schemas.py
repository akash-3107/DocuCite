from typing import Literal

from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=10)


class Source(BaseModel):
    chunk_id: int
    source: str
    page: int
    text: str
    score: float | None = None


class AskResponse(BaseModel):
    answer: str
    standalone_question: str
    sources: list[Source]
    query_id: int | None
    latency_ms: int


class FeedbackRequest(BaseModel):
    query_id: int
    rating: Literal[-1, 1]
    comment: str | None = Field(default=None, max_length=1000)


class DocumentOut(BaseModel):
    filename: str
    chunks_stored: int
    status: Literal["ingested", "duplicate"]