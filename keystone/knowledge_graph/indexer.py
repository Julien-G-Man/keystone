from collections.abc import Sequence
from typing import Protocol

from keystone.ingestion.models import DocumentChunk
from keystone.models import GraphExtraction
from keystone.prompts import (
    GRAPH_EXTRACTION_SYSTEM_PROMPT,
    build_graph_extraction_user_prompt,
)
from keystone.rag.chat_models import StructuredChatModel


class GraphChunkWriter(Protocol):
    async def upsert_chunk(
        self,
        chunk: DocumentChunk,
        extraction: GraphExtraction,
    ) -> None: ...


class KnowledgeGraphIndexer:
    def __init__(
        self,
        model: StructuredChatModel,
        graph_store: GraphChunkWriter,
    ):
        self.model = model
        self.graph_store = graph_store

    async def index_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        for chunk in chunks:
            extraction = await self.model.complete(
                system_prompt=GRAPH_EXTRACTION_SYSTEM_PROMPT,
                user_prompt=build_graph_extraction_user_prompt(chunk.content),
                response_model=GraphExtraction,
            )
            extraction = GraphExtraction.model_validate(extraction)
            await self.graph_store.upsert_chunk(chunk, extraction)
