import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from keystone.api.graph import router
from keystone.ingestion.models import DocumentChunk, ParsedDocument
from keystone.ingestion.pipeline import Ingester
from keystone.knowledge_graph.indexer import KnowledgeGraphIndexer
from keystone.knowledge_graph.retrieval import GraphRetriever
from keystone.models import (
    GraphEntity,
    GraphExtraction,
    GraphQueryEntities,
    GraphRelationship,
    GraphSearchResponse,
    SearchResult,
)


@pytest.mark.asyncio
async def test_ingester_indexes_chunks_in_optional_graph_indexer():
    chunk = DocumentChunk("chunk-1", "doc-1", "Ada founded Company A.", 0)
    events = []

    class FakeParser:
        def parse(self, file_path):
            return ParsedDocument(
                document_id="doc-1",
                source=file_path,
                content=chunk.content,
            )

    class FakeChunker:
        def chunk(self, document):
            return [chunk]

    class FakeEmbedder:
        async def embed_documents(self, texts):
            return [[0.1, 0.2]]

    class FakeVectorStore:
        async def add_chunks(self, chunks, embeddings):
            events.append("vector")

    class FakeBM25Store:
        async def upsert_chunks(self, chunks):
            events.append("bm25")

    class FakeGraphIndexer:
        async def index_chunks(self, chunks):
            assert chunks == [chunk]
            events.append("graph")

    ingester = Ingester(
        parser=FakeParser(),
        chunkers={"structural": FakeChunker()},
        embedding_provider=FakeEmbedder(),
        vector_store=FakeVectorStore(),
        bm25_store=FakeBM25Store(),
        graph_indexer=FakeGraphIndexer(),
    )

    result = await ingester.ingest("document.pdf")

    assert result.chunks_created == 1
    assert events == ["vector", "bm25", "graph"]


@pytest.mark.asyncio
async def test_indexer_extracts_and_persists_each_chunk():
    chunks = [
        DocumentChunk("chunk-1", "doc-1", "Ada founded Company A.", 0),
        DocumentChunk("chunk-2", "doc-1", "Grace worked at Company B.", 1),
    ]

    class FakeModel:
        def __init__(self):
            self.prompts = []

        async def complete(self, **kwargs):
            self.prompts.append(kwargs)
            return GraphExtraction(
                entities=[
                    GraphEntity(name="Ada", entity_type="person"),
                    GraphEntity(name="Company A", entity_type="organization"),
                ],
                relationships=[
                    GraphRelationship(
                        source_entity="Ada",
                        target_entity="Company A",
                        relation_type="founded",
                    )
                ],
            )

    class FakeStore:
        def __init__(self):
            self.indexed = []

        async def upsert_chunk(self, chunk, extraction):
            self.indexed.append((chunk, extraction))

    model = FakeModel()
    store = FakeStore()

    await KnowledgeGraphIndexer(model, store).index_chunks(chunks)

    assert len(model.prompts) == 2
    assert model.prompts[0]["response_model"] is GraphExtraction
    assert "Ada founded Company A." in model.prompts[0]["user_prompt"]
    assert [chunk for chunk, _ in store.indexed] == chunks
    assert all(extraction.entities for _, extraction in store.indexed)


def test_extraction_rejects_relationships_with_missing_entities():
    with pytest.raises(ValidationError, match="must reference extracted entities"):
        GraphExtraction(
            entities=[GraphEntity(name="Ada", entity_type="person")],
            relationships=[
                GraphRelationship(
                    source_entity="Ada",
                    target_entity="Company A",
                    relation_type="founded",
                )
            ],
        )


@pytest.mark.asyncio
async def test_graph_retriever_extracts_query_entities_and_returns_evidence():
    evidence = SearchResult(
        chunk_id="chunk-1",
        content="Ada founded Company A.",
        score=1.0,
        payload={"document_id": "doc-1"},
    )

    class FakeModel:
        async def complete(self, **kwargs):
            assert kwargs["response_model"] is GraphQueryEntities
            return GraphQueryEntities(entity_names=[" Ada Lovelace "])

    class FakeStore:
        async def search_entities(self, entity_names, limit):
            assert entity_names == ["Ada Lovelace"]
            assert limit == 3
            return [evidence]

    response = await GraphRetriever(FakeModel(), FakeStore()).search(
        "  Who worked with Ada Lovelace?  ",
        limit=3,
    )

    assert response.question == "Who worked with Ada Lovelace?"
    assert response.entity_names == ["Ada Lovelace"]
    assert response.results == [evidence]


@pytest.mark.asyncio
async def test_graph_retriever_skips_store_when_query_has_no_entities():
    class FakeModel:
        async def complete(self, **kwargs):
            return GraphQueryEntities(entity_names=[])

    class FakeStore:
        async def search_entities(self, entity_names, limit):
            raise AssertionError("Store should not be queried")

    response = await GraphRetriever(FakeModel(), FakeStore()).search("Why?")

    assert response.entity_names == []
    assert response.results == []


def test_graph_search_route_uses_configured_retriever():
    expected = GraphSearchResponse(
        question="Who founded Company A?",
        entity_names=["Company A"],
        results=[],
    )

    class FakeRetriever:
        async def search(self, question, limit):
            assert question == expected.question
            assert limit == 5
            return expected

    app = FastAPI()
    app.include_router(router)
    app.state.graph_retriever = FakeRetriever()

    with TestClient(app) as client:
        response = client.post(
            "/graph/search",
            json={"question": expected.question},
        )

    assert response.status_code == 200
    assert response.json() == expected.model_dump()


def test_graph_search_route_returns_service_unavailable_if_unconfigured():
    app = FastAPI()
    app.include_router(router)

    with TestClient(app) as client:
        response = client.post(
            "/graph/search",
            json={"question": "Who founded Company A?"},
        )

    assert response.status_code == 503
