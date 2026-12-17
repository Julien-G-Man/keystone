import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from keystone.agent.agent import Agent
from keystone.api.agent import router
from keystone.models import (
    AgentDecision,
    AgentRequest,
    AgentResponse,
    AnswerClaim,
    ClaimReview,
    GraphSearchResponse,
    SearchResult,
)


def result(chunk_id, content):
    return SearchResult(
        chunk_id=chunk_id,
        content=content,
        score=1.0,
        payload={
            "document_id": "doc-1",
            "chunk_index": 0,
            "section": "Notes",
            "page_numbers": [1],
        },
    )


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    async def complete(self, *, system_prompt, user_prompt, response_model):
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "response_model": response_model,
            }
        )
        response = next(self.responses)
        assert isinstance(response, response_model)
        return response


class FakeHybridSearcher:
    def __init__(self, results_by_query):
        self.results_by_query = results_by_query
        self.calls = []

    async def search(self, query, limit, candidate_limit):
        self.calls.append((query, limit, candidate_limit))
        return self.results_by_query.get(query, [])


class FakeGraphRetriever:
    def __init__(self, results_by_query):
        self.results_by_query = results_by_query
        self.calls = []

    async def search(self, question, limit):
        self.calls.append((question, limit))
        return GraphSearchResponse(
            question=question,
            entity_names=["Ada"],
            results=self.results_by_query.get(question, []),
        )


@pytest.mark.asyncio
async def test_react_loop_uses_hybrid_and_graph_tools_then_verifies_claims():
    question = "What connects Ada to the project?"
    hybrid_result = result("chunk-hybrid", "Ada founded the project.")
    graph_result = result("chunk-graph", "Ada is related to the project.")
    model = FakeModel(
        [
            AgentDecision(
                action="tool_call",
                tool="hybrid_search",
                query="Ada project",
            ),
            AgentDecision(
                action="tool_call",
                tool="knowledge_graph_search",
                query="Ada project",
            ),
            AgentDecision(
                action="final",
                claims=[
                    AnswerClaim(
                        text="Ada founded the project.",
                        citation_ids=["chunk-hybrid", "chunk-graph"],
                    )
                ],
            ),
            ClaimReview(verdict="supported"),
        ]
    )
    hybrid = FakeHybridSearcher({"Ada project": [hybrid_result]})
    graph = FakeGraphRetriever({"Ada project": [graph_result]})

    response = await Agent(
        model=model,
        hybrid_searcher=hybrid,
        graph_retriever=graph,
    ).answer(f"  {question}  ")

    assert response.question == question
    assert response.abstained is False
    assert response.answer == (
        "- Ada founded the project. [chunk-hybrid, chunk-graph]"
    )
    assert [call.tool for call in response.tool_calls] == [
        "hybrid_search",
        "knowledge_graph_search",
    ]
    assert [citation.chunk_id for citation in response.citations] == [
        "chunk-hybrid",
        "chunk-graph",
    ]
    assert hybrid.calls == [("Ada project", 5, 30)]
    assert graph.calls == [("Ada project", 5)]
    second_turn = json.loads(model.calls[1]["user_prompt"])
    assert second_turn["previous_steps"][0]["observations"][0]["chunk_id"] == (
        "chunk-hybrid"
    )
    assert model.calls[0]["response_model"] is AgentDecision
    assert model.calls[-1]["response_model"] is ClaimReview


@pytest.mark.asyncio
async def test_react_loop_can_finish_after_one_search():
    model = FakeModel(
        [
            AgentDecision(
                action="tool_call",
                tool="hybrid_search",
                query="company policy",
            ),
            AgentDecision(
                action="final",
                claims=[
                    AnswerClaim(
                        text="The policy is in effect.",
                        citation_ids=["chunk-1"],
                    )
                ],
            ),
            ClaimReview(verdict="supported"),
        ]
    )
    hybrid = FakeHybridSearcher(
        {"company policy": [result("chunk-1", "The policy is in effect.")]}
    )
    graph = FakeGraphRetriever({})

    response = await Agent(
        model=model,
        hybrid_searcher=hybrid,
        graph_retriever=graph,
    ).answer("What is the policy?")

    assert response.abstained is False
    assert len(response.tool_calls) == 1
    assert graph.calls == []


@pytest.mark.asyncio
async def test_react_loop_abstains_when_no_claim_is_supported():
    model = FakeModel(
        [
            AgentDecision(
                action="tool_call",
                tool="hybrid_search",
                query="company policy",
            ),
            AgentDecision(
                action="final",
                claims=[
                    AnswerClaim(
                        text="The policy applies worldwide.",
                        citation_ids=["chunk-1"],
                    )
                ],
            ),
            ClaimReview(verdict="unsupported"),
        ]
    )
    hybrid = FakeHybridSearcher(
        {"company policy": [result("chunk-1", "The policy is in effect.")]}
    )
    graph = FakeGraphRetriever({})

    response = await Agent(
        model=model,
        hybrid_searcher=hybrid,
        graph_retriever=graph,
    ).answer("What is the policy?")

    assert response.abstained is True
    assert response.claims == []
    assert response.citations == []


@pytest.mark.asyncio
async def test_react_loop_rejects_unknown_citation_ids():
    model = FakeModel(
        [
            AgentDecision(
                action="final",
                claims=[
                    AnswerClaim(
                        text="Unsupported claim.",
                        citation_ids=["missing-chunk"],
                    )
                ],
            )
        ]
    )
    agent = Agent(
        model=model,
        hybrid_searcher=FakeHybridSearcher({}),
        graph_retriever=FakeGraphRetriever({}),
    )

    with pytest.raises(ValueError, match="unknown chunk IDs"):
        await agent.answer("Question?")


@pytest.mark.asyncio
async def test_react_loop_stops_repeated_tool_query():
    action = AgentDecision(
        action="tool_call",
        tool="hybrid_search",
        query="same query",
    )
    model = FakeModel([action, action])
    agent = Agent(
        model=model,
        hybrid_searcher=FakeHybridSearcher({"same query": []}),
        graph_retriever=FakeGraphRetriever({}),
    )

    with pytest.raises(ValueError, match="repeated hybrid_search"):
        await agent.answer("Question?")


@pytest.mark.asyncio
async def test_react_loop_enforces_iteration_limit():
    model = FakeModel(
        [
            AgentDecision(
                action="tool_call",
                tool="hybrid_search",
                query="first",
            ),
            AgentDecision(
                action="tool_call",
                tool="hybrid_search",
                query="second",
            ),
        ]
    )
    agent = Agent(
        model=model,
        hybrid_searcher=FakeHybridSearcher({"first": [], "second": []}),
        graph_retriever=FakeGraphRetriever({}),
        max_iterations=2,
    )

    with pytest.raises(RuntimeError, match="max_iterations"):
        await agent.answer("Question?")


def test_agent_request_rejects_blank_question():
    with pytest.raises(ValueError, match="Question must not be empty"):
        AgentRequest(question="  ")


def test_agent_route_returns_the_agent_response():
    expected = AgentResponse(
        question="What is the policy?",
        answer="Verified answer [chunk-1]",
        claims=[],
        citations=[],
        tool_calls=[],
        abstained=False,
    )

    class FakeAgent:
        async def answer(self, question):
            assert question == expected.question
            return expected

    app = FastAPI()
    app.include_router(router)
    app.state.agent = FakeAgent()

    with TestClient(app) as client:
        response = client.post(
            "/agent/answer",
            json={"question": expected.question},
        )

    assert response.status_code == 200
    assert response.json() == expected.model_dump()


def test_agent_route_returns_service_unavailable_if_unconfigured():
    app = FastAPI()
    app.include_router(router)

    with TestClient(app) as client:
        response = client.post(
            "/agent/answer",
            json={"question": "What is the policy?"},
        )

    assert response.status_code == 503
