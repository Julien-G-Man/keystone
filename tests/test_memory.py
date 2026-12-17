from datetime import UTC, datetime

import pytest
from keystone.memory.service import MemoryService
from keystone.models import (
    ConversationTurn,
    LongTermMemory,
    MemoryExtraction,
)
from keystone.stores.redis_sessions import RedisSessionStore


class FakePipeline:
    def __init__(self, client):
        self.client = client
        self.operations = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return None

    def rpush(self, key, *values):
        self.operations.append(("rpush", key, values))
        return self

    def ltrim(self, key, start, end):
        self.operations.append(("ltrim", key, start, end))
        return self

    def expire(self, key, seconds):
        self.operations.append(("expire", key, seconds))
        return self

    def incr(self, key):
        self.operations.append(("incr", key))
        return self

    async def execute(self):
        results = []
        for operation in self.operations:
            if operation[0] == "rpush":
                _, key, values = operation
                self.client.lists.setdefault(key, []).extend(values)
                results.append(len(self.client.lists[key]))
            elif operation[0] == "ltrim":
                _, key, start, end = operation
                values = self.client.lists.get(key, [])
                start = start if start >= 0 else max(0, len(values) + start)
                end = end if end >= 0 else len(values) + end
                self.client.lists[key] = values[start : end + 1]
                results.append(True)
            elif operation[0] == "expire":
                _, key, seconds = operation
                self.client.expirations[key] = seconds
                results.append(True)
            elif operation[0] == "incr":
                _, key = operation
                self.client.counters[key] = self.client.counters.get(key, 0) + 1
                results.append(self.client.counters[key])
        return results


class FakeRedis:
    def __init__(self):
        self.lists = {}
        self.counters = {}
        self.expirations = {}

    def pipeline(self, transaction=True):
        assert transaction is True
        return FakePipeline(self)

    async def lrange(self, key, start, end):
        return self.lists.get(key, [])[start:]

    async def aclose(self):
        pass


@pytest.mark.asyncio
async def test_redis_sessions_keep_bounded_turns_and_refresh_ttl():
    client = FakeRedis()
    store = RedisSessionStore(client, ttl_seconds=120, max_turns=1)

    assert await store.append_turns("user-a", "session-a", "one", "reply one") == 1
    assert await store.append_turns("user-a", "session-a", "two", "reply two") == 2

    turns = await store.get_turns("user-a", "session-a")
    assert [(turn.role, turn.content) for turn in turns] == [
        ("user", "two"),
        ("assistant", "reply two"),
    ]
    assert all(value == 120 for value in client.expirations.values())
    assert await store.get_turns("user-b", "session-a") == []


@pytest.mark.asyncio
async def test_memory_service_summarizes_at_interval_and_embeds_facts():
    turns = [
        ConversationTurn(role="user", content="I prefer concise answers."),
        ConversationTurn(role="assistant", content="Understood."),
    ]

    class SessionStore:
        count = 0

        async def append_turns(self, *args):
            self.count += 1
            return self.count

        async def get_turns(self, user_id, session_id):
            return turns

    class VectorStore:
        written_records = None

        async def get_session_memories(self, user_id, session_id):
            return []

        async def replace_session_memories(self, user_id, session_id, records):
            self.written_records = records

        async def search(self, user_id, query_vector, limit):
            return []

    class Embedder:
        def __init__(self):
            self.calls = []

        async def embed_documents(self, texts):
            self.calls.append(texts)
            return [[float(index), 0.1] for index, _ in enumerate(texts)]

        async def embed_query(self, query):
            return [0.1, 0.2]

    class ChatModel:
        def __init__(self):
            self.calls = 0

        async def complete(self, *, system_prompt, user_prompt, response_model):
            self.calls += 1
            assert "I prefer concise answers." in user_prompt
            return MemoryExtraction(
                summary="The user prefers concise answers.",
                facts=["Prefers concise answers."],
            )

    session_store = SessionStore()
    vector_store = VectorStore()
    embedder = Embedder()
    model = ChatModel()
    service = MemoryService(
        session_store,
        vector_store,
        embedder,
        model,
        summary_interval_turns=2,
    )

    first = await service.record_turn(
        user_id="user-a",
        session_id="session-a",
        user_message="I prefer concise answers.",
        assistant_message="Understood.",
    )
    second = await service.record_turn(
        user_id="user-a",
        session_id="session-a",
        user_message="Please keep doing that.",
        assistant_message="I will.",
    )

    assert first.summarized is False
    assert second.summarized is True
    assert second.long_term_memories_written == 2
    assert model.calls == 1
    assert embedder.calls == [
        [
            "The user prefers concise answers.",
            "Prefers concise answers.",
        ]
    ]
    assert [row[0] for row in vector_store.written_records] == [
        "summary",
        "fact",
    ]


@pytest.mark.asyncio
async def test_memory_recall_embeds_query_once_and_scopes_vector_search():
    class SessionStore:
        async def get_turns(self, user_id, session_id):
            return [ConversationTurn(role="user", content="I like concise answers.")]

    class VectorStore:
        async def search(self, user_id, query_vector, limit):
            assert user_id == "user-a"
            assert query_vector == [0.2, 0.3]
            assert limit == 3
            return [
                LongTermMemory(
                    memory_id="memory-1",
                    kind="fact",
                    session_id="session-old",
                    content="Prefers concise answers.",
                    created_at=datetime.now(UTC),
                    similarity=0.9,
                )
            ]

    class Embedder:
        def __init__(self):
            self.calls = 0

        async def embed_query(self, query):
            self.calls += 1
            return [0.2, 0.3]

    class ChatModel:
        async def complete(self, **kwargs):
            raise AssertionError("recall should not call the chat model")

    embedder = Embedder()
    service = MemoryService(
        SessionStore(),
        VectorStore(),
        embedder,
        ChatModel(),
    )
    response = await service.recall(
        user_id="user-a",
        session_id="session-current",
        query="How should replies be written?",
        limit=3,
    )

    assert embedder.calls == 1
    assert len(response.recent_turns) == 1
    assert response.memories[0].content == "Prefers concise answers."

