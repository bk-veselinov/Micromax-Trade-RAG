"""Request and response models for the REST API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.rag.retriever import Hit

Source = Literal["product", "category", "service", "knowledge", "branch"]
Mode = Literal["vector", "bm25", "hybrid"]


class Request(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # "   " counts as empty


class SearchRequest(Request):
    query: str = Field(min_length=1, max_length=500, examples=["челно уплътнение за помпа"])
    k: int | None = Field(None, ge=1, le=20)
    source: Source | None = None
    mode: Mode | None = None


class SearchHit(BaseModel):
    chunk_id: str
    title: str | None
    url: str | None
    source: str
    score: float
    distance: float
    vector_rank: int | None
    bm25_rank: int | None
    text: str

    @classmethod
    def from_hit(cls, h: Hit) -> "SearchHit":
        m = h.metadata
        return cls(
            chunk_id=h.chunk_id,
            title=m.get("title"),
            url=m.get("permalink"),
            source=m["type"],
            score=round(h.score, 4),
            distance=round(h.distance, 4),
            vector_rank=h.vector_rank,
            bm25_rank=h.bm25_rank,
            text=h.text[:500],  # preview, not the whole chunk
        )


class SearchResponse(BaseModel):
    query: str
    mode: Mode
    hits: list[SearchHit]


class AskRequest(Request):
    question: str = Field(min_length=1, max_length=1000, examples=["Ремонтирате ли помпи WILO?"])
    source: Source | None = None


class SourceRef(BaseModel):
    title: str | None
    url: str | None
    chunk_id: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceRef]


# TODO(phase-5): ChatRequest {session_id, message} / ChatResponse
