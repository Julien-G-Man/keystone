from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EmbeddingResponse(BaseModel):
    text: str


class SearchResult(BaseModel):
    chunk_id: str
    content: str
    score: float
    payload: dict[str, Any] = Field(default_factory=dict)


class AgenticRAGRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty")
        return value


class RelevanceAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    relevant_chunk_ids: list[str]
    sufficient: bool
    follow_up_query: str | None = None

    @field_validator("follow_up_query")
    @classmethod
    def normalize_follow_up_query(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class AnswerClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    citation_ids: list[str] = Field(min_length=1)


class ClaimDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[AnswerClaim]


class ClaimReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["supported", "unsupported", "uncertain"]


class SearchRound(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    retrieved_chunk_ids: list[str]
    relevant_chunk_ids: list[str]
    sufficient: bool


class RAGCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    document_id: str | None = None
    chunk_index: int | None = None
    section: str | None = None
    page_numbers: list[int] = Field(default_factory=list)
    excerpt: str


class VerifiedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    citation_ids: list[str]


class AgenticRAGResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str
    answer: str
    claims: list[VerifiedClaim]
    citations: list[RAGCitation]
    search_rounds: list[SearchRound]
    abstained: bool