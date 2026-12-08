from datetime import UTC, datetime
from typing import Annotated, Any, Literal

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


class ConversationTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MemoryExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(max_length=10_000)
    facts: list[Annotated[str, Field(max_length=1_000)]] = Field(
        default_factory=list,
        max_length=50,
    )

    @field_validator("summary")
    @classmethod
    def normalize_summary(cls, value: str) -> str:
        return value.strip()

    @field_validator("facts")
    @classmethod
    def normalize_facts(cls, values: list[str]) -> list[str]:
        normalized = []
        for value in values:
            fact = value.strip()
            if fact and fact not in normalized:
                normalized.append(fact)
        return normalized


class MemoryTurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: str = Field(min_length=1, max_length=128)
    session_id: str = Field(min_length=1, max_length=128)
    user_message: str = Field(min_length=1, max_length=20_000)
    assistant_message: str = Field(min_length=1, max_length=20_000)

    @field_validator("user_id", "session_id", "user_message", "assistant_message")
    @classmethod
    def normalize_nonempty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty")
        return value


class MemoryTurnResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_turn_count: int
    summarized: bool
    long_term_memories_written: int


class MemoryRecallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: str = Field(min_length=1, max_length=128)
    session_id: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=4_000)
    limit: int = Field(default=5, ge=1, le=50)

    @field_validator("user_id", "session_id", "query")
    @classmethod
    def normalize_nonempty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty")
        return value


class LongTermMemory(BaseModel):
    model_config = ConfigDict(extra="forbid")
    memory_id: str
    kind: Literal["summary", "fact"]
    session_id: str
    content: str
    created_at: datetime
    similarity: float | None = None


class MemoryRecallResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recent_turns: list[ConversationTurn]
    memories: list[LongTermMemory]