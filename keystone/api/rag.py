from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from keystone.models import AgenticRAGRequest, AgenticRAGResponse
from keystone.rag.agentic_rag import AgenticRAG

router = APIRouter()


def get_agentic_rag(request: Request) -> AgenticRAG:
    agentic_rag = getattr(request.app.state, "agentic_rag", None)
    if agentic_rag is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agentic RAG is not configured",
        )
    return agentic_rag


@router.post("/answer", response_model=AgenticRAGResponse)
async def answer_question(
    body: AgenticRAGRequest,
    agentic_rag: Annotated[AgenticRAG, Depends(get_agentic_rag)],
) -> AgenticRAGResponse:
    answer = await agentic_rag.answer(body.question)
    return answer
