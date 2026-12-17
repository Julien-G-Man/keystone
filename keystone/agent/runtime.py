import json
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode
from keystone.agent.finalize import AnswerFinalizer
from keystone.agent.state import AgentState
from keystone.models import (
    AgentDecision,
    AgentToolCall,
    SearchResult,
)
from keystone.prompts import AGENT_SYSTEM_PROMPT, build_agent_turn_user_prompt
from keystone.rag.chat_models import StructuredChatModel


def _add_evidence(
    evidence_by_id: dict[str, SearchResult],
    result: SearchResult,
    tool_name: str,
) -> None:
    existing = evidence_by_id.get(result.chunk_id)
    if existing is None:
        evidence_by_id[result.chunk_id] = result.model_copy(
            update={
                "payload": {
                    **result.payload,
                    "retrieval_sources": [tool_name],
                }
            }
        )
        return

    sources = list(existing.payload.get("retrieval_sources", []))
    if tool_name not in sources:
        sources.append(tool_name)
    evidence_by_id[result.chunk_id] = existing.model_copy(
        update={
            "payload": {
                **existing.payload,
                "retrieval_sources": sources,
            }
        }
    )


def build_agent_graph(
    *,
    model: StructuredChatModel,
    tools: list[BaseTool],
    max_iterations: int,
    finalizer: AnswerFinalizer,
):
    async def agent_step(state: AgentState) -> dict[str, Any]:
        decision = await model.complete(
            system_prompt=AGENT_SYSTEM_PROMPT,
            user_prompt=build_agent_turn_user_prompt(
                question=state["question"],
                previous_steps=state["previous_steps"],
            ),
            response_model=AgentDecision,
        )
        decision = AgentDecision.model_validate(decision)
        decision_count = state["decision_count"] + 1
        update: dict[str, Any] = {
            "decision": decision,
            "decision_count": decision_count,
        }

        if decision.action == "tool_call":
            tool_name = decision.tool
            query = decision.query
            if tool_name is None or query is None:
                raise ValueError("Tool call is missing its tool or query")

            call_key = (tool_name, query.casefold())
            if call_key in state["attempted_calls"]:
                raise ValueError(
                    f"Agent repeated {tool_name} with the same query: {query}"
                )
            update["attempted_calls"] = {*state["attempted_calls"], call_key}
            update["messages"] = [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": tool_name,
                            "args": {"query": query},
                            "id": f"agent-tool-{uuid4().hex}",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        return update

    def route_decision(state: AgentState) -> str:
        decision = state["decision"]
        if decision is None:
            raise RuntimeError("Agent produced no decision")
        return "tools" if decision.action == "tool_call" else "finalize"

    async def collect_observation(
        state: AgentState,
    ) -> dict[str, Any]:
        message = state["messages"][-1]
        if not isinstance(message, ToolMessage) or not isinstance(
            message.content,
            str,
        ):
            raise TypeError("ToolNode returned an unexpected tool message")

        raw_results = json.loads(message.content)
        if not isinstance(raw_results, list):
            raise TypeError("Search tool returned a non-list result")
        results = [
            SearchResult.model_validate(result) for result in raw_results
        ]

        decision = state["decision"]
        if decision is None or decision.tool is None or decision.query is None:
            raise RuntimeError("Tool result has no matching agent decision")

        evidence_by_id = dict(state["evidence_by_id"])
        for result in results:
            _add_evidence(evidence_by_id, result, decision.tool)

        previous_steps = [
            *state["previous_steps"],
            {
                "tool": decision.tool,
                "query": decision.query,
                "observations": [
                    {
                        "chunk_id": result.chunk_id,
                        "content": result.content,
                    }
                    for result in results
                ],
            },
        ]
        tool_calls = [
            *state["tool_calls"],
            AgentToolCall(
                tool=decision.tool,
                query=decision.query,
                retrieved_chunk_ids=[
                    result.chunk_id for result in results
                ],
            ),
        ]
        return {
            "evidence_by_id": evidence_by_id,
            "previous_steps": previous_steps,
            "tool_calls": tool_calls,
        }

    def route_after_tool(state: AgentState) -> str:
        if state["decision_count"] >= max_iterations:
            return "iteration_limit"
        return "agent"

    async def finalize_step(state: AgentState) -> dict[str, Any]:
        decision = state["decision"]
        if decision is None or decision.action != "final":
            raise RuntimeError("Agent cannot finalize without a final decision")
        response = await finalizer.finalize(
            question=state["question"],
            claims=decision.claims,
            evidence_by_id=state["evidence_by_id"],
            tool_calls=state["tool_calls"],
        )
        return {"response": response}

    async def raise_iteration_limit(state: AgentState) -> dict[str, Any]:
        raise RuntimeError(
            "Agent reached max_iterations without a final response"
        )

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_step)
    workflow.add_node("tools", ToolNode(tools))
    workflow.add_node("collect_observation", collect_observation)
    workflow.add_node("finalize", finalize_step)
    workflow.add_node("iteration_limit", raise_iteration_limit)
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges(
        "agent",
        route_decision,
        {"tools": "tools", "finalize": "finalize"},
    )
    workflow.add_edge("tools", "collect_observation")
    workflow.add_conditional_edges(
        "collect_observation",
        route_after_tool,
        {"agent": "agent", "iteration_limit": "iteration_limit"},
    )
    workflow.add_edge("finalize", END)
    workflow.add_edge("iteration_limit", END)
    return workflow.compile()
