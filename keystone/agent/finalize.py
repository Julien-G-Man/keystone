from keystone.models import (
    AgentResponse,
    AgentToolCall,
    AnswerClaim,
    ClaimReview,
    RAGCitation,
    SearchResult,
    VerifiedClaim,
)
from keystone.prompts import (
    CLAIM_REVIEW_SYSTEM_PROMPT,
    build_claim_review_user_prompt,
)
from keystone.rag.chat_models import StructuredChatModel


class AnswerFinalizer:
    def __init__(self, model: StructuredChatModel):
        self.model = model

    async def finalize(
        self,
        *,
        question: str,
        claims: list[AnswerClaim],
        evidence_by_id: dict[str, SearchResult],
        tool_calls: list[AgentToolCall],
    ) -> AgentResponse:
        citation_ids = {
            chunk_id for claim in claims for chunk_id in claim.citation_ids
        }
        unknown_ids = citation_ids - evidence_by_id.keys()
        if unknown_ids:
            raise ValueError(
                "Final answer referenced unknown chunk IDs: "
                + ", ".join(sorted(unknown_ids))
            )

        verified_claims = await self._verify_claims(claims, evidence_by_id)
        used_citation_ids = {
            chunk_id
            for claim in verified_claims
            for chunk_id in claim.citation_ids
        }
        citations = [
            self._citation(evidence_by_id[chunk_id])
            for chunk_id in evidence_by_id
            if chunk_id in used_citation_ids
        ]
        answer = "\n".join(
            f"- {claim.text} [{', '.join(claim.citation_ids)}]"
            for claim in verified_claims
        )
        if not answer:
            answer = "I couldn't find sufficient verified evidence to answer."

        return AgentResponse(
            question=question,
            answer=answer,
            claims=verified_claims,
            citations=citations,
            tool_calls=tool_calls,
            abstained=not bool(verified_claims),
        )

    async def _verify_claims(
        self,
        claims: list[AnswerClaim],
        evidence_by_id: dict[str, SearchResult],
    ) -> list[VerifiedClaim]:
        verified_claims = []
        for claim in claims:
            review = await self.model.complete(
                system_prompt=CLAIM_REVIEW_SYSTEM_PROMPT,
                user_prompt=build_claim_review_user_prompt(
                    claim.text,
                    [
                        {
                            "chunk_id": chunk_id,
                            "text": evidence_by_id[chunk_id].content,
                        }
                        for chunk_id in claim.citation_ids
                    ],
                ),
                response_model=ClaimReview,
            )
            review = ClaimReview.model_validate(review)
            if review.verdict == "supported":
                verified_claims.append(
                    VerifiedClaim(
                        text=claim.text,
                        citation_ids=claim.citation_ids,
                    )
                )
        return verified_claims

    @staticmethod
    def _citation(result: SearchResult) -> RAGCitation:
        payload = result.payload
        return RAGCitation(
            chunk_id=result.chunk_id,
            document_id=payload.get("document_id"),
            chunk_index=payload.get("chunk_index"),
            section=payload.get("section"),
            page_numbers=payload.get("page_numbers", []),
            excerpt=result.content,
        )
