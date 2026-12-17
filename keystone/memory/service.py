import asyncio

from keystone.embeddings import EmbeddingProvider
from keystone.models import (
    MemoryExtraction,
    MemoryRecallResponse,
    MemoryTurnResponse,
)
from keystone.prompts import (
    MEMORY_EXTRACTION_SYSTEM_PROMPT,
    build_memory_extraction_user_prompt,
)
from keystone.rag.chat_models import StructuredChatModel
from keystone.stores.pgvector_memory import PgVectorMemoryStore
from keystone.stores.redis_sessions import RedisSessionStore


class MemoryService:
    def __init__(
        self,
        session_store: RedisSessionStore,
        vector_store: PgVectorMemoryStore,
        embedding_provider: EmbeddingProvider,
        chat_model: StructuredChatModel,
        summary_interval_turns: int = 5,
    ):
        if summary_interval_turns < 1:
            raise ValueError("summary_interval_turns must be positive")
        self.session_store = session_store
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.chat_model = chat_model
        self.summary_interval_turns = summary_interval_turns

    async def record_turn(
        self,
        *,
        user_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> MemoryTurnResponse:
        turn_count = await self.session_store.append_turns(
            user_id,
            session_id,
            user_message,
            assistant_message,
        )
        if turn_count % self.summary_interval_turns:
            return MemoryTurnResponse(
                session_turn_count=turn_count,
                summarized=False,
                long_term_memories_written=0,
            )

        recent_turns = await self.session_store.get_turns(user_id, session_id)
        recent_turns = recent_turns[-self.summary_interval_turns * 2 :]
        previous_memories = await self.vector_store.get_session_memories(
            user_id,
            session_id,
        )
        extraction = await self.chat_model.complete(
            system_prompt=MEMORY_EXTRACTION_SYSTEM_PROMPT,
            user_prompt=build_memory_extraction_user_prompt(
                previous_memories=[
                    {"kind": memory.kind, "content": memory.content}
                    for memory in previous_memories
                ],
                recent_turns=[
                    {"role": turn.role, "content": turn.content}
                    for turn in recent_turns
                ],
            ),
            response_model=MemoryExtraction,
        )
        extraction = MemoryExtraction.model_validate(extraction)

        records: list[tuple[str, str]] = []
        if extraction.summary:
            records.append(("summary", extraction.summary))
        records.extend(("fact", fact) for fact in extraction.facts)
        if not records:
            return MemoryTurnResponse(
                session_turn_count=turn_count,
                summarized=True,
                long_term_memories_written=0,
            )

        embeddings = await self.embedding_provider.embed_documents(
            [content for _, content in records]
        )
        if len(embeddings) != len(records):
            raise ValueError("Embedding provider returned an unexpected count")

        await self.vector_store.replace_session_memories(
            user_id,
            session_id,
            [
                (kind, content, embedding)
                for (kind, content), embedding in zip(records, embeddings)
            ],
        )
        return MemoryTurnResponse(
            session_turn_count=turn_count,
            summarized=True,
            long_term_memories_written=len(records),
        )

    async def recall(
        self,
        *,
        user_id: str,
        session_id: str,
        query: str,
        limit: int = 5,
    ) -> MemoryRecallResponse:
        query_vector, recent_turns = await asyncio.gather(
            self.embedding_provider.embed_query(query),
            self.session_store.get_turns(user_id, session_id),
        )
        memories = await self.vector_store.search(
            user_id,
            query_vector,
            limit,
        )
        return MemoryRecallResponse(
            recent_turns=recent_turns,
            memories=memories,
        )
