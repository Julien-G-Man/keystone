from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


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


def normalize_entity_name(name: str) -> str:
    return " ".join(name.casefold().split())


class GraphEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=256)
    entity_type: str = Field(min_length=1, max_length=100)

    @field_validator("name", "entity_type")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty")
        return value


class GraphRelationship(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_entity: str = Field(min_length=1, max_length=256)
    target_entity: str = Field(min_length=1, max_length=256)
    relation_type: str = Field(min_length=1, max_length=100)

    @field_validator("source_entity", "target_entity", "relation_type")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty")
        return value


class GraphExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entities: list[GraphEntity] = Field(default_factory=list, max_length=100)
    relationships: list[GraphRelationship] = Field(
        default_factory=list,
        max_length=200,
    )

    @model_validator(mode="after")
    def validate_relationship_entities(self) -> "GraphExtraction":
        entity_names = {normalize_entity_name(entity.name) for entity in self.entities}
        unknown_names = {
            normalize_entity_name(name)
            for relation in self.relationships
            for name in (relation.source_entity, relation.target_entity)
            if normalize_entity_name(name) not in entity_names
        }
        if unknown_names:
            raise ValueError(
                "Relationships must reference extracted entities: "
                + ", ".join(sorted(unknown_names))
            )
        return self


class GraphQueryEntities(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entity_names: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("entity_names")
    @classmethod
    def normalize_entities(cls, values: list[str]) -> list[str]:
        normalized = []
        seen = set()
        for value in values:
            name = value.strip()
            normalized_name = normalize_entity_name(name)
            if name and normalized_name not in seen:
                normalized.append(name)
                seen.add(normalized_name)
        return normalized


class GraphSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=4_000)
    limit: int = Field(default=5, ge=1, le=30)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty")
        return value


class GraphSearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str
    entity_names: list[str]
    results: list[SearchResult]


AgentToolName = Literal["hybrid_search", "knowledge_graph_search"]


class AgentDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["tool_call", "final"]
    tool: AgentToolName | None = None
    query: str | None = Field(default=None, min_length=1, max_length=4_000)
    claims: list[AnswerClaim] = Field(default_factory=list, max_length=30)

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Tool query must not be empty")
        return value

    @model_validator(mode="after")
    def validate_action_fields(self) -> "AgentDecision":
        if self.action == "tool_call":
            if self.tool is None or self.query is None:
                raise ValueError("tool_call requires a tool and query")
            if self.claims:
                raise ValueError("tool_call cannot include final claims")
        elif self.tool is not None or self.query is not None:
            raise ValueError("final action cannot include a tool or query")
        return self


class AgentToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: AgentToolName
    query: str
    retrieved_chunk_ids: list[str]


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=4_000)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty")
        return value


class AgentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str
    answer: str
    claims: list[VerifiedClaim]
    citations: list[RAGCitation]
    tool_calls: list[AgentToolCall]
    abstained: bool
