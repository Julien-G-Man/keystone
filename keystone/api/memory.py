from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from keystone.memory.service import MemoryService
from keystone.models import (
    MemoryRecallRequest,
    MemoryRecallResponse,
    MemoryTurnRequest,
    MemoryTurnResponse,
)

router = APIRouter()


def get_memory_service(request: Request) -> MemoryService:
    memory_service = getattr(request.app.state, "memory_service", None)
    if memory_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory service is not configured",
        )
    return memory_service


@router.post("/memory/turns", response_model=MemoryTurnResponse)
async def record_memory_turn(
    body: MemoryTurnRequest,
    memory_service: Annotated[MemoryService, Depends(get_memory_service)],
) -> MemoryTurnResponse:
    return await memory_service.record_turn(
        user_id=body.user_id,
        session_id=body.session_id,
        user_message=body.user_message,
        assistant_message=body.assistant_message,
    )


@router.post("/memory/recall", response_model=MemoryRecallResponse)
async def recall_memory(
    body: MemoryRecallRequest,
    memory_service: Annotated[MemoryService, Depends(get_memory_service)],
) -> MemoryRecallResponse:
    return await memory_service.recall(
        user_id=body.user_id,
        session_id=body.session_id,
        query=body.query,
        limit=body.limit,
    )
