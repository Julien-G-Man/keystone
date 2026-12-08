from fastapi.testclient import TestClient
from src import main
from src.models import AgenticRAGResponse
from src.settings import Settings


def test_app_composes_services_and_serves_answer_route(monkeypatch):
    events = []

    class FakeChatModel:
        async def close(self):
            events.append("chat.close")

    class FakeQdrantStore:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def connect(self):
            events.append("qdrant.connect")

        async def create_collection(self):
            events.append("qdrant.create_collection")

        async def close(self):
            events.append("qdrant.close")

    class FakeBM25Store:
        def __init__(self, dsn):
            self.dsn = dsn

        async def initialize(self):
            events.append("bm25.initialize")

    class FakeAgenticRAG:
        def __init__(self, searcher, model):
            self.searcher = searcher
            self.model = model

        async def answer(self, question):
            return AgenticRAGResponse(
                question=question,
                answer="I couldn't find sufficient verified evidence to answer.",
                claims=[],
                citations=[],
                search_rounds=[],
                abstained=True,
            )

    monkeypatch.setattr(main, "_embedding_provider", lambda settings: object())
    monkeypatch.setattr(main, "_chat_model", lambda settings: FakeChatModel())
    monkeypatch.setattr(main, "QdrantStore", FakeQdrantStore)
    monkeypatch.setattr(main, "PostgresBM25Store", FakeBM25Store)
    monkeypatch.setattr(main, "DocumentParser", object)
    monkeypatch.setattr(main, "StructuralChunker", object)
    monkeypatch.setattr(main, "RecursiveChunker", object)
    monkeypatch.setattr(main, "SemanticChunker", lambda embedder: object())
    monkeypatch.setattr(main, "HybridSearcher", lambda vector, bm25: object())
    monkeypatch.setattr(main, "AgenticRAG", FakeAgenticRAG)

    app = main.create_app(settings=Settings(postgres_dsn="postgresql://test"))

    with TestClient(app) as client:
        response = client.post("/answer", json={"question": "What is the policy?"})

        assert response.status_code == 200
        assert response.json()["question"] == "What is the policy?"
        assert response.json()["abstained"] is True
        assert "/documents/ingest" in app.openapi()["paths"]

    assert events == [
        "qdrant.connect",
        "qdrant.create_collection",
        "bm25.initialize",
        "qdrant.close",
        "chat.close",
    ]
