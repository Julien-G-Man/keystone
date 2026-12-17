import pytest

from keystone.ingestion.models import DocumentChunk, ParsedDocument
from keystone.ingestion.pipeline import Ingester
from keystone.stores.qdrant import QdrantStore


@pytest.mark.asyncio
async def test_ingester_indexes_same_chunks_in_vector_and_bm25_stores():
    chunk = DocumentChunk(
        chunk_id="chunk-1",
        document_id="document-1",
        content="A searchable chunk",
        chunk_index=0,
    )

    class FakeParser:
        def parse(self, file_path):
            return ParsedDocument(
                document_id="document-1",
                source=file_path,
                content=chunk.content,
            )

    class FakeChunker:
        def chunk(self, document):
            return [chunk]

    class FakeEmbedder:
        async def embed_documents(self, texts):
            assert texts == [chunk.content]
            return [[0.1, 0.2]]

    class FakeVectorStore:
        async def add_chunks(self, chunks, embeddings):
            assert chunks == [chunk]
            assert embeddings == [[0.1, 0.2]]

    class FakeBM25Store:
        async def upsert_chunks(self, chunks):
            assert chunks == [chunk]

    ingester = Ingester(
        parser=FakeParser(),
        chunkers={"structural": FakeChunker()},
        embedding_provider=FakeEmbedder(),
        vector_store=FakeVectorStore(),
        bm25_store=FakeBM25Store(),
    )

    result = await ingester.ingest("document.pdf")

    assert result.document_id == "document-1"
    assert result.chunks_created == 1


@pytest.mark.asyncio
async def test_qdrant_store_uses_chunk_id_and_keeps_search_payload():
    chunk = DocumentChunk(
        chunk_id="9c0a1ede-f611-4c02-9352-7dfad7a4083d",
        document_id="document-1",
        content="A searchable chunk",
        chunk_index=0,
    )

    class FakeClient:
        async def upsert(self, collection_name, points, wait):
            self.points = points

    store = QdrantStore(embedder=None)
    store._client = FakeClient()

    await store.add_chunks([chunk], [[0.1, 0.2]])

    point = store._client.points[0]
    assert point.id == chunk.chunk_id
    assert point.payload["content"] == chunk.content
    assert point.payload["document_id"] == chunk.document_id
