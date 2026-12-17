from fastapi import FastAPI
from fastapi.testclient import TestClient
from keystone.api.memory import router
from keystone.models import MemoryRecallResponse, MemoryTurnResponse


def test_memory_routes_delegate_to_injected_service():
    class FakeMemoryService:
        async def record_turn(self, **kwargs):
            assert kwargs == {
                "user_id": "user-1",
                "session_id": "session-1",
                "user_message": "Remember this preference.",
                "assistant_message": "I will.",
            }
            return MemoryTurnResponse(
                session_turn_count=1,
                summarized=False,
                long_term_memories_written=0,
            )

        async def recall(self, **kwargs):
            assert kwargs == {
                "user_id": "user-1",
                "session_id": "session-1",
                "query": "What preference?",
                "limit": 5,
            }
            return MemoryRecallResponse(recent_turns=[], memories=[])

    app = FastAPI()
    app.state.memory_service = FakeMemoryService()
    app.include_router(router)

    with TestClient(app) as client:
        stored = client.post(
            "/memory/turns",
            json={
                "user_id": "user-1",
                "session_id": "session-1",
                "user_message": "Remember this preference.",
                "assistant_message": "I will.",
            },
        )
        recalled = client.post(
            "/memory/recall",
            json={
                "user_id": "user-1",
                "session_id": "session-1",
                "query": "What preference?",
            },
        )

    assert stored.status_code == 200
    assert stored.json()["session_turn_count"] == 1
    assert recalled.status_code == 200
    assert recalled.json() == {"recent_turns": [], "memories": []}


def test_memory_routes_return_service_unavailable_when_not_configured():
    app = FastAPI()
    app.include_router(router)

    with TestClient(app) as client:
        response = client.post(
            "/memory/recall",
            json={
                "user_id": "user-1",
                "session_id": "session-1",
                "query": "Anything remembered?",
            },
        )

    assert response.status_code == 503
    assert response.json()["detail"] == "Memory service is not configured"
