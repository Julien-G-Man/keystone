import asyncio
from collections.abc import Sequence
from typing import Protocol

from keystone.embeddings import EmbeddingProvider
from keystone.ingestion.chunking import DocumentChunker
from keystone.ingestion.models import DocumentChunk, IngestionResult
from keystone.ingestion.parsing import DocumentParser


class VectorChunkWriter(Protocol):
    async def add_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        ...


class BM25ChunkWriter(Protocol):
    async def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        ...


class GraphChunkIndexer(Protocol):
    async def index_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        ...


class Ingester:
    def __init__(
        self,
        parser: DocumentParser,
        chunkers: dict[str, DocumentChunker],
        embedding_provider: EmbeddingProvider,
        vector_store: VectorChunkWriter,
        bm25_store: BM25ChunkWriter,
        graph_indexer: GraphChunkIndexer | None = None,
    ):
        self.parser = parser
        self.chunkers = chunkers
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.graph_indexer = graph_indexer

    async def ingest(self, file_path: str, strategy: str = "structural"):

        document = await asyncio.to_thread(self.parser.parse, file_path)

        chunker = self.chunkers.get(strategy)

        if chunker is None:
            raise ValueError(
                f"Unknown chunking strategy: {strategy}"
            )

        if strategy == "semantic":
            chunks = await chunker.chunk(document)
        else:
            chunks = chunker.chunk(document)

        if chunks:
            texts = [chunk.content for chunk in chunks]
            embeddings = await self.embedding_provider.embed_documents(texts)

            await self.vector_store.add_chunks(chunks, embeddings)
            await self.bm25_store.upsert_chunks(chunks)
            if self.graph_indexer is not None:
                await self.graph_indexer.index_chunks(chunks)

        return IngestionResult(
            document_id=document.document_id,
            chunks_created=len(chunks),
            strategy=strategy
        )
