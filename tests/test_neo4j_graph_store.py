import pytest

from keystone.ingestion.models import DocumentChunk
from keystone.models import (
    GraphEntity,
    GraphExtraction,
    GraphRelationship,
)
from keystone.stores.neo4j_graph import Neo4jGraphStore


class FakeResult:
    def __init__(self, records=()):
        self.records = records

    async def consume(self):
        return None

    def __aiter__(self):
        async def iterate():
            for record in self.records:
                yield record

        return iterate()


class FakeSession:
    def __init__(self, driver):
        self.driver = driver

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def execute_write(self, callback):
        await callback(self)

    async def run(self, query, **parameters):
        self.driver.calls.append((query, parameters))
        return FakeResult(self.driver.records)


class FakeDriver:
    def __init__(self):
        self.calls = []
        self.records = []

    def session(self, database):
        assert database == "neo4j"
        return FakeSession(self)

    async def close(self):
        return None


@pytest.mark.asyncio
async def test_upsert_replaces_existing_chunk_provenance_and_uses_safe_relation_data(
    monkeypatch,
):
    driver = FakeDriver()
    monkeypatch.setattr(
        "keystone.stores.neo4j_graph.AsyncGraphDatabase.driver",
        lambda *args, **kwargs: driver,
    )
    store = Neo4jGraphStore("bolt://localhost:7687", "neo4j", "password")
    chunk = DocumentChunk("chunk-1", "doc-1", "Ada founded Company A.", 0)
    extraction = GraphExtraction(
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

    await store.upsert_chunk(chunk, extraction)

    chunk_query, chunk_parameters = driver.calls[0]
    relationship_query, relationship_parameters = driver.calls[1]
    assert "OPTIONAL MATCH" in chunk_query
    assert "DELETE mention" in chunk_query
    assert "source_chunk_id: $chunk_id" in chunk_query
    assert "MERGE (source)-[:RELATED_TO" in relationship_query
    assert "relation_type: relation.relation_type" in relationship_query
    assert chunk_parameters["chunk_id"] == "chunk-1"
    assert relationship_parameters["relationships"][0]["relation_type"] == "founded"


@pytest.mark.asyncio
async def test_search_returns_source_chunk_provenance_and_normalizes_entities(
    monkeypatch,
):
    driver = FakeDriver()
    driver.records = [
        {
            "chunk_id": "chunk-1",
            "content": "Ada founded Company A.",
            "document_id": "doc-1",
            "chunk_index": 0,
            "section": "History",
            "page_numbers": [2],
            "score": 1.0,
        }
    ]
    monkeypatch.setattr(
        "keystone.stores.neo4j_graph.AsyncGraphDatabase.driver",
        lambda *args, **kwargs: driver,
    )
    store = Neo4jGraphStore("bolt://localhost:7687", "neo4j", "password")

    results = await store.search_entities([" Ada  Lovelace ", "ada lovelace"])

    query, parameters = driver.calls[0]
    assert "relation.source_chunk_id" in query
    assert parameters["entity_names"] == ["ada lovelace"]
    assert results[0].chunk_id == "chunk-1"
    assert results[0].payload == {
        "document_id": "doc-1",
        "chunk_index": 0,
        "section": "History",
        "page_numbers": [2],
        "retrieval_source": "knowledge_graph",
    }


@pytest.mark.asyncio
async def test_search_rejects_non_positive_result_limit(monkeypatch):
    driver = FakeDriver()
    monkeypatch.setattr(
        "keystone.stores.neo4j_graph.AsyncGraphDatabase.driver",
        lambda *args, **kwargs: driver,
    )
    store = Neo4jGraphStore("bolt://localhost:7687", "neo4j", "password")

    with pytest.raises(ValueError, match="limit must be positive"):
        await store.search_entities(["Ada"], limit=0)
