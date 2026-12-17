from types import SimpleNamespace

import pytest
from keystone.rag.retrieval import (
    HybridSearcher,
    SearchResult,
    reciprocal_rank_fusion,
)
from keystone.stores import postgres_bm25
from keystone.stores.postgres_bm25 import PostgresBM25Store


def test_rrf_combines_rankings_and_deduplicates_chunks():
    lexical = [
        SearchResult(chunk_id="a", content="alpha", score=1.0),
        SearchResult(chunk_id="b", content="bravo", score=0.5),
    ]
    semantic = [
        SearchResult(chunk_id="b", content="bravo", score=0.9),
        SearchResult(chunk_id="c", content="charlie", score=0.7),
    ]

    fused = reciprocal_rank_fusion([lexical, semantic])

    assert [result.chunk_id for result in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx((1 / 62) + (1 / 61))


@pytest.mark.asyncio
async def test_hybrid_search_reranks_fused_candidates():
    class FakeBM25Store:
        async def search(self, query, limit):
            return [
                SearchResult(
                    chunk_id="lexical",
                    content="keyword result",
                    score=0.8,
                )
            ]

    class FakeVectorStore:
        async def search(self, query, limit):
            return [
                SimpleNamespace(
                    id="semantic",
                    score=0.9,
                    payload={"content": "meaning-based result"},
                )
            ]

    class FakeReranker:
        def predict(self, query, documents):
            assert query == "test query"
            assert set(documents) == {
                "keyword result",
                "meaning-based result",
            }
            return [0.2, 0.9]

    searcher = HybridSearcher(
        FakeVectorStore(),
        FakeBM25Store(),
        reranker=FakeReranker(),
    )

    results = await searcher.search("test query", limit=1, candidate_limit=2)

    assert len(results) == 1
    assert results[0].chunk_id == "semantic"
    assert results[0].score == pytest.approx(0.9)


@pytest.mark.asyncio
async def test_hybrid_search_rejects_malformed_qdrant_payload():
    class FakeBM25Store:
        async def search(self, query, limit):
            return []

    class FakeVectorStore:
        async def search(self, query, limit):
            return [SimpleNamespace(id="bad-point", score=0.1, payload={})]

    searcher = HybridSearcher(
        FakeVectorStore(),
        FakeBM25Store(),
        reranker=SimpleNamespace(predict=lambda query, documents: []),
    )

    with pytest.raises(TypeError, match="missing its content payload"):
        await searcher.search("test query", limit=1, candidate_limit=1)


@pytest.mark.asyncio
async def test_postgres_search_uses_paradedb_bm25(monkeypatch):
    observed = {}

    class FakeCursor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return None

        async def execute(self, query, params):
            observed["query"] = query
            observed["params"] = params

        async def fetchall(self):
            return [("chunk-1", "doc-1", 0, "matched text", None, [], {}, 0.8)]

    cursor = FakeCursor()

    class FakeConnection:
        async def execute(self, query):
            observed.setdefault("setup_queries", []).append(query)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return None

        def cursor(self):
            return cursor

    class FakeAsyncConnection:
        @staticmethod
        async def connect(dsn):
            return FakeConnection()

    monkeypatch.setattr(
        postgres_bm25,
        "psycopg",
        SimpleNamespace(AsyncConnection=FakeAsyncConnection),
    )

    store = PostgresBM25Store("postgresql://test")
    await store.initialize()
    results = await store.search("leave policy", limit=7)

    assert any(
        "CREATE EXTENSION IF NOT EXISTS pg_search CASCADE" in query
        for query in observed["setup_queries"]
    )
    assert any(
        "USING paradedb (chunk_id, content)" in query
        for query in observed["setup_queries"]
    )
    assert "pdb.score(chunk_id)" in observed["query"]
    assert "content ||| %s" in observed["query"]
    assert "ts_rank_cd" not in observed["query"]
    assert observed["params"] == ("leave policy", 7)
    assert results[0].chunk_id == "chunk-1"
