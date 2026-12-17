from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from keystone.stores import pgvector_memory
from keystone.stores.pgvector_memory import PgVectorMemoryStore


class FakeCursor:
    def __init__(self, observed):
        self.observed = observed

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return None

    async def execute(self, query, params=None):
        self.observed["cursor_query"] = query
        self.observed["cursor_params"] = params

    async def executemany(self, query, rows):
        self.observed["executemany_query"] = query
        self.observed["executemany_rows"] = rows

    async def fetchall(self):
        return [
            (
                uuid4(),
                "fact",
                "session-old",
                "Prefers concise answers.",
                datetime.now(UTC),
                0.9,
            )
        ]


class FakeConnection:
    def __init__(self, observed):
        self.observed = observed

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return None

    async def execute(self, query, params=None):
        self.observed.setdefault("queries", []).append((query, params))

    def cursor(self):
        return FakeCursor(self.observed)


@pytest.mark.asyncio
async def test_pgvector_memory_initializes_extension_and_dimensioned_hnsw(monkeypatch):
    observed = {}

    class FakeAsyncConnection:
        @staticmethod
        async def connect(dsn):
            return FakeConnection(observed)

    monkeypatch.setattr(
        pgvector_memory,
        "psycopg",
        SimpleNamespace(AsyncConnection=FakeAsyncConnection),
    )

    await PgVectorMemoryStore("postgresql://test", 384).initialize()

    queries = [query for query, _ in observed["queries"]]
    assert "CREATE EXTENSION IF NOT EXISTS vector" in queries
    table_query = next(query for query in queries if "CREATE TABLE" in query)
    index_query = next(query for query in queries if "USING hnsw" in query)
    assert "embedding vector(384)" in table_query
    assert "vector_cosine_ops" in index_query


@pytest.mark.asyncio
async def test_pgvector_memory_search_is_scoped_to_user(monkeypatch):
    observed = {}

    class FakeAsyncConnection:
        @staticmethod
        async def connect(dsn):
            return FakeConnection(observed)

    monkeypatch.setattr(
        pgvector_memory,
        "psycopg",
        SimpleNamespace(AsyncConnection=FakeAsyncConnection),
    )

    results = await PgVectorMemoryStore(
        "postgresql://test",
        3_072,
    ).search(
        user_id="user-a",
        query_vector=[0.1] * 3_072,
        limit=4,
    )

    query = observed["cursor_query"]
    params = observed["cursor_params"]
    assert "embedding <=> %s::halfvec" in query
    assert "WHERE user_id = %s" in query
    assert params[1] == "user-a"
    assert params[3] == 4
    assert results[0].kind == "fact"
    assert results[0].similarity == 0.9


def test_pgvector_memory_rejects_bad_dimensions_and_non_finite_values():
    with pytest.raises(ValueError, match="between 1 and 4000"):
        PgVectorMemoryStore("postgresql://test", 4_001)

    store = PgVectorMemoryStore("postgresql://test", 2)
    with pytest.raises(ValueError, match="must be finite"):
        store._serialize_vector([0.1, float("nan")])


@pytest.mark.asyncio
async def test_pgvector_memory_replaces_only_the_requested_user_session(
    monkeypatch,
):
    observed = {}

    class FakeAsyncConnection:
        @staticmethod
        async def connect(dsn):
            return FakeConnection(observed)

    monkeypatch.setattr(
        pgvector_memory,
        "psycopg",
        SimpleNamespace(AsyncConnection=FakeAsyncConnection),
    )

    await PgVectorMemoryStore("postgresql://test", 2).replace_session_memories(
        user_id="user-a",
        session_id="session-a",
        records=[("fact", "Prefers concise answers.", [0.1, 0.2])],
    )

    delete_query, delete_params = observed["queries"][0]
    assert "WHERE user_id = %s AND session_id = %s" in delete_query
    assert delete_params == ("user-a", "session-a")
    assert "VALUES (%s, %s, %s, %s, %s, %s::vector)" in observed[
        "executemany_query"
    ]
    inserted = observed["executemany_rows"][0]
    assert inserted[1:5] == (
        "user-a",
        "session-a",
        "fact",
        "Prefers concise answers.",
    )
    assert inserted[5] == "[0.1,0.2]"
