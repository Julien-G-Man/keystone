from typing import Any, TypeVar

from pydantic import BaseModel
from keystone.models import (
    AgenticRAGResponse,
    ClaimDraft,
    ClaimReview,
    RAGCitation,
    RelevanceAssessment,
    SearchResult,
    SearchRound,
    VerifiedClaim,
)
from keystone.prompts import (
    CLAIM_DRAFT_SYSTEM_PROMPT,
    CLAIM_REVIEW_SYSTEM_PROMPT,
    RELEVANCE_SYSTEM_PROMPT,
    build_claim_draft_user_prompt,
    build_claim_review_user_prompt,
    build_relevance_user_prompt,
)

from .chat_models import StructuredChatModel
from .retrieval import HybridSearcher

ModelT = TypeVar("ModelT", bound=BaseModel)


class AgenticRAG:
    def __init__(
        self,
        searcher: HybridSearcher,
        model: StructuredChatModel,
        max_search_rounds: int = 3,
        result_limit: int = 5,
        candidate_limit: int = 30,
    ):
        if max_search_rounds < 1:
            raise ValueError("max_search_rounds must be positive")
        if result_limit < 1:
            raise ValueError("result_limit must be positive")
        if candidate_limit < result_limit:
            raise ValueError("candidate_limit must be at least result_limit")

        self.searcher = searcher
        self.model = model
        self.max_search_rounds = max_search_rounds
        self.result_limit = result_limit
        self.candidate_limit = candidate_limit

    async def _complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ModelT],
    ) -> ModelT:
        response = await self.model.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
        )
        return response_model.model_validate(response)

    async def answer(self, question: str) -> AgenticRAGResponse:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")

        current_query = question
        attempted_queries: set[str] = set()
        relevant_evidence: dict[str, SearchResult] = {}
        search_rounds: list[SearchRound] = []
        sufficient_evidence = False

        for _ in range(self.max_search_rounds):
            if current_query in attempted_queries:
                break
            attempted_queries.add(current_query)

            results = await self.searcher.search(
                current_query,
                limit=self.result_limit,
                candidate_limit=self.candidate_limit,
            )
            result_by_id = {result.chunk_id: result for result in results}

            assessment = await self._complete(
                system_prompt=RELEVANCE_SYSTEM_PROMPT,
                user_prompt=build_relevance_user_prompt(
                    original_question=question,
                    search_query=current_query,
                    passages=[
                        {"chunk_id": result.chunk_id, "text": result.content}
                        for result in results
                    ],
                    prior_relevant_passages=[
                        {"chunk_id": chunk_id, "text": result.content}
                        for chunk_id, result in relevant_evidence.items()
                    ],
                    searches_remaining_after_this=(
                        self.max_search_rounds - len(search_rounds) - 1
                    ),
                ),
                response_model=RelevanceAssessment,
            )
            unknown_ids = set(assessment.relevant_chunk_ids) - set(result_by_id)
            if unknown_ids:
                raise ValueError(
                    "Relevance assessment referenced unknown chunk IDs: "
                    + ", ".join(sorted(unknown_ids))
                )

            for chunk_id in assessment.relevant_chunk_ids:
                relevant_evidence[chunk_id] = result_by_id[chunk_id]

            sufficient_evidence = assessment.sufficient and bool(relevant_evidence)
            search_rounds.append(
                SearchRound(
                    query=current_query,
                    retrieved_chunk_ids=list(result_by_id),
                    relevant_chunk_ids=assessment.relevant_chunk_ids,
                    sufficient=sufficient_evidence,
                )
            )
            if sufficient_evidence:
                break

            follow_up_query = assessment.follow_up_query
            if (
                len(search_rounds) >= self.max_search_rounds
                or follow_up_query is None
                or follow_up_query in attempted_queries
            ):
                break
            current_query = follow_up_query

        citations_by_id = {
            chunk_id: self._citation(result)
            for chunk_id, result in relevant_evidence.items()
        }
        if not sufficient_evidence:
            return self._abstention(
                question=question,
                search_rounds=search_rounds,
                citations=list(citations_by_id.values()),
            )

        evidence = [
            {"chunk_id": chunk_id, "text": result.content}
            for chunk_id, result in relevant_evidence.items()
        ]
        draft = await self._complete(
            system_prompt=CLAIM_DRAFT_SYSTEM_PROMPT,
            user_prompt=build_claim_draft_user_prompt(question, evidence),
            response_model=ClaimDraft,
        )

        verified_claims: list[VerifiedClaim] = []
        for claim in draft.claims:
            unknown_ids = set(claim.citation_ids) - set(citations_by_id)
            if unknown_ids:
                raise ValueError(
                    "Answer claim referenced unknown chunk IDs: "
                    + ", ".join(sorted(unknown_ids))
                )

            cited_evidence = [
                {"chunk_id": chunk_id, "text": relevant_evidence[chunk_id].content}
                for chunk_id in claim.citation_ids
            ]
            review = await self._complete(
                system_prompt=CLAIM_REVIEW_SYSTEM_PROMPT,
                user_prompt=build_claim_review_user_prompt(
                    claim.text,
                    cited_evidence,
                ),
                response_model=ClaimReview,
            )
            if review.verdict == "supported":
                verified_claims.append(
                    VerifiedClaim(
                        text=claim.text,
                        citation_ids=claim.citation_ids,
                    )
                )

        used_citation_ids = {
            chunk_id
            for claim in verified_claims
            for chunk_id in claim.citation_ids
        }
        final_citations = [
            citations_by_id[chunk_id]
            for chunk_id in citations_by_id
            if chunk_id in used_citation_ids
        ]
        answer = "\n".join(
            f"- {claim.text} "
            f"[{', '.join(claim.citation_ids)}]"
            for claim in verified_claims
        )
        if not answer:
            return self._abstention(
                question=question,
                search_rounds=search_rounds,
                citations=[],
            )

        return AgenticRAGResponse(
            question=question,
            answer=answer,
            claims=verified_claims,
            citations=final_citations,
            search_rounds=search_rounds,
            abstained=False,
        )

    @staticmethod
    def _citation(result: SearchResult) -> RAGCitation:
        payload: dict[str, Any] = result.payload
        return RAGCitation(
            chunk_id=result.chunk_id,
            document_id=payload.get("document_id"),
            chunk_index=payload.get("chunk_index"),
            section=payload.get("section"),
            page_numbers=payload.get("page_numbers", []),
            excerpt=result.content,
        )

    @staticmethod
    def _abstention(
        question: str,
        search_rounds: list[SearchRound],
        citations: list[RAGCitation],
    ) -> AgenticRAGResponse:
        return AgenticRAGResponse(
            question=question,
            answer="I couldn't find sufficient verified evidence to answer.",
            claims=[],
            citations=citations,
            search_rounds=search_rounds,
            abstained=True,
        )
