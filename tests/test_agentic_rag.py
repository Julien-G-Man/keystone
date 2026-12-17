from types import SimpleNamespace

import pytest
from keystone.models import (
    AnswerClaim,
    ClaimDraft,
    ClaimReview,
    RelevanceAssessment,
    SearchResult,
)
from keystone.rag.agentic_rag import AgenticRAG
from keystone.rag.chat_models import OllamaStructuredChatModel, OpenAIStructuredChatModel


class FakeSearcher:
    def __init__(self, results_by_query):
        self.results_by_query = results_by_query
        self.queries = []

    async def search(self, query, limit, candidate_limit):
        self.queries.append(query)
        return self.results_by_query.get(query, [])


class FakeStructuredModel:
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


def result(chunk_id, content):
    return SearchResult(
        chunk_id=chunk_id,
        content=content,
        score=1.0,
        payload={
            "document_id": "doc-1",
            "chunk_index": 0,
            "section": "Policy",
            "page_numbers": [2],
        },
    )


@pytest.mark.asyncio
async def test_agentic_rag_rewrites_search_and_returns_verified_citations():
    first = result("chunk-1", "The policy applies to full-time staff.")
    second = result("chunk-2", "Full-time staff receive 20 days of annual leave.")
    searcher = FakeSearcher({"annual leave policy": [first], "leave allowance": [second]})
    model = FakeStructuredModel(
        [
            RelevanceAssessment(
                relevant_chunk_ids=["chunk-1"],
                sufficient=False,
                follow_up_query="leave allowance",
            ),
            RelevanceAssessment(
                relevant_chunk_ids=["chunk-2"],
                sufficient=True,
            ),
            ClaimDraft(
                claims=[
                    AnswerClaim(
                        text="Full-time staff receive 20 days of annual leave.",
                        citation_ids=["chunk-2"],
                    )
                ]
            ),
            ClaimReview(verdict="supported"),
        ]
    )
    rag = AgenticRAG(searcher, model, max_search_rounds=3)

    response = await rag.answer("annual leave policy")

    assert searcher.queries == ["annual leave policy", "leave allowance"]
    assert len(response.search_rounds) == 2
    assert response.search_rounds[0].sufficient is False
    assert response.search_rounds[1].sufficient is True
    assert response.abstained is False
    assert response.citations[0].chunk_id == "chunk-2"
    assert "[chunk-2]" in response.answer


@pytest.mark.asyncio
async def test_agentic_rag_can_mark_accumulated_evidence_sufficient():
    first = result("chunk-1", "The policy provides annual leave.")
    searcher = FakeSearcher({"question": [first], "rewrite": []})
    model = FakeStructuredModel(
        [
            RelevanceAssessment(
                relevant_chunk_ids=["chunk-1"],
                sufficient=False,
                follow_up_query="rewrite",
            ),
            RelevanceAssessment(
                relevant_chunk_ids=[],
                sufficient=True,
            ),
            ClaimDraft(
                claims=[
                    AnswerClaim(
                        text="The policy provides annual leave.",
                        citation_ids=["chunk-1"],
                    )
                ]
            ),
            ClaimReview(verdict="supported"),
        ]
    )
    rag = AgenticRAG(searcher, model, max_search_rounds=2)

    response = await rag.answer("question")

    assert response.abstained is False
    assert response.claims[0].citation_ids == ["chunk-1"]
    assert len(response.search_rounds) == 2
    assert response.search_rounds[1].sufficient is True


@pytest.mark.asyncio
async def test_agentic_rag_abstains_when_no_search_has_sufficient_evidence():
    searcher = FakeSearcher({"unanswered": [result("chunk-1", "Unrelated content.")], "rewrite": []})
    model = FakeStructuredModel(
        [
            RelevanceAssessment(
                relevant_chunk_ids=[],
                sufficient=False,
                follow_up_query="rewrite",
            ),
            RelevanceAssessment(
                relevant_chunk_ids=[],
                sufficient=False,
            ),
        ]
    )
    rag = AgenticRAG(searcher, model, max_search_rounds=2)

    response = await rag.answer("unanswered")

    assert response.abstained is True
    assert response.claims == []
    assert response.citations == []
    assert len(response.search_rounds) == 2
    assert len(model.calls) == 2


@pytest.mark.asyncio
async def test_agentic_rag_drops_claims_that_verifier_does_not_support():
    searcher = FakeSearcher({"question": [result("chunk-1", "The policy starts Monday.")]})
    model = FakeStructuredModel(
        [
            RelevanceAssessment(
                relevant_chunk_ids=["chunk-1"],
                sufficient=True,
            ),
            ClaimDraft(
                claims=[
                    AnswerClaim(
                        text="The policy starts Monday and applies worldwide.",
                        citation_ids=["chunk-1"],
                    )
                ]
            ),
            ClaimReview(verdict="uncertain"),
        ]
    )
    rag = AgenticRAG(searcher, model)

    response = await rag.answer("question")

    assert response.abstained is True
    assert response.claims == []
    assert response.citations == []


@pytest.mark.asyncio
async def test_agentic_rag_rejects_unknown_relevance_citations():
    searcher = FakeSearcher({"question": [result("known", "Evidence.") ]})
    model = FakeStructuredModel(
        [
            RelevanceAssessment(
                relevant_chunk_ids=["not-retrieved"],
                sufficient=True,
            )
        ]
    )
    rag = AgenticRAG(searcher, model)

    with pytest.raises(ValueError, match="unknown chunk IDs"):
        await rag.answer("question")


@pytest.mark.asyncio
async def test_agentic_rag_rejects_unknown_claim_citations():
    searcher = FakeSearcher({"question": [result("known", "Evidence.") ]})
    model = FakeStructuredModel(
        [
            RelevanceAssessment(
                relevant_chunk_ids=["known"],
                sufficient=True,
            ),
            ClaimDraft(
                claims=[
                    AnswerClaim(
                        text="Claim.",
                        citation_ids=["not-retrieved"],
                    )
                ]
            ),
        ]
    )
    rag = AgenticRAG(searcher, model)

    with pytest.raises(ValueError, match="unknown chunk IDs"):
        await rag.answer("question")


@pytest.mark.asyncio
async def test_agentic_rag_validates_round_limits():
    with pytest.raises(ValueError, match="max_search_rounds"):
        AgenticRAG(FakeSearcher({}), FakeStructuredModel([]), max_search_rounds=0)

    with pytest.raises(ValueError, match="candidate_limit"):
        AgenticRAG(
            FakeSearcher({}),
            FakeStructuredModel([]),
            result_limit=5,
            candidate_limit=4,
        )


@pytest.mark.asyncio
async def test_openai_adapter_uses_requested_pydantic_response_model():
    observed = {}

    class FakeCompletions:
        async def parse(self, **kwargs):
            observed.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            refusal=None,
                            parsed=RelevanceAssessment(
                                relevant_chunk_ids=["chunk-1"],
                                sufficient=True,
                            ),
                        )
                    )
                ]
            )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )
    model = OpenAIStructuredChatModel(model="test-model", client=client)

    result = await model.complete(
        system_prompt="Judge evidence.",
        user_prompt="Question and evidence.",
        response_model=RelevanceAssessment,
    )

    assert result.relevant_chunk_ids == ["chunk-1"]
    assert observed["model"] == "test-model"
    assert observed["response_format"] is RelevanceAssessment


@pytest.mark.asyncio
async def test_ollama_adapter_uses_response_schema_and_validates_json():
    observed = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "message": {
                    "content": (
                        '{"relevant_chunk_ids":["chunk-1"],"sufficient":true,'
                        '"follow_up_query":null}'
                    )
                }
            }

    class FakeHTTPClient:
        async def post(self, path, json):
            observed["path"] = path
            observed["json"] = json
            return FakeResponse()

    model = OllamaStructuredChatModel(
        model="local-model",
        client=FakeHTTPClient(),
    )

    result = await model.complete(
        system_prompt="Judge evidence.",
        user_prompt="Question and evidence.",
        response_model=RelevanceAssessment,
    )

    assert result.relevant_chunk_ids == ["chunk-1"]
    assert observed["path"] == "/api/chat"
    assert observed["json"]["model"] == "local-model"
    assert observed["json"]["format"] == RelevanceAssessment.model_json_schema()
