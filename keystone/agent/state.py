from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from keystone.models import (
    AgentDecision,
    AgentResponse,
    AgentToolCall,
    AgentToolName,
    SearchResult,
)


class AgentState(TypedDict):
    question: str
    messages: Annotated[list[AnyMessage], add_messages]
    previous_steps: list[dict[str, Any]]
    evidence_by_id: dict[str, SearchResult]
    tool_calls: list[AgentToolCall]
    attempted_calls: set[tuple[AgentToolName, str]]
    decision_count: int
    decision: AgentDecision | None
    response: AgentResponse | None
