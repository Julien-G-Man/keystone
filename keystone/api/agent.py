from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from keystone.agent.agent import Agent
from keystone.models import AgentRequest, AgentResponse

router = APIRouter()


def get_agent(request: Request) -> Agent:
    agent = getattr(request.app.state, "agent", None)
    if agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent is not configured",
        )
    return agent


@router.post("/agent/answer", response_model=AgentResponse)
async def answer_with_agent(
    body: AgentRequest,
    agent: Annotated[Agent, Depends(get_agent)],
) -> AgentResponse:
    return await agent.answer(body.question)
