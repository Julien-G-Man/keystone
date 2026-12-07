import asyncio
from src.vector_store import QdrantStore
from src.embedding import EmbeddingProvider
from src.ingestion.parsing import DocumentParser
from src.ingestion.chunking import DocumentChunker
from src.ingestion.models import IngestionResult
from src.hybrid_search import PostgresBM25Store

class Ingester:
    def __init__(
        self,
        parser: DocumentParser,
        chunkers: dict[str, DocumentChunker],
        embedding_provider: EmbeddingProvider,
        vector_store: QdrantStore,
        bm25_store: PostgresBM25Store | None = None,
    ):
        self.parser = parser
        self.chunkers = chunkers
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.bm25_store = bm25_store

    async def ingest(self, file_path: str, 
            strategy: str = "structural"):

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
            if self.bm25_store is not None:
                await self.bm25_store.upsert_chunks(chunks)

        return IngestionResult(
            document_id=document.document_id,
            chunks_created=len(chunks),
            strategy=strategy
        )