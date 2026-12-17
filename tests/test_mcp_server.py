from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import cast

import pytest
from mcp import Client
from mcp.server import MCPServer
from keystone.agent.agent import Agent
from keystone.mcp.server import AgentContext, create_mcp_server
from keystone.models import AgentResponse


class FakeAgent:
    def __init__(self, response: AgentResponse):
        self.response = response
        self.questions: list[str] = []

    async def answer(self, question: str) -> AgentResponse:
        self.questions.append(question)
        return self.response


@pytest.mark.asyncio
async def test_mcp_answer_tool_delegates_to_agent_and_returns_structured_response():
    expected = AgentResponse(
        question="What is the retention policy?",
        answer="- Records are retained for seven years. [chunk-1]",
        claims=[
            {
                "text": "Records are retained for seven years.",
                "citation_ids": ["chunk-1"],
            }
        ],
        citations=[
            {
                "chunk_id": "chunk-1",
                "document_id": "policy",
                "chunk_index": 0,
                "section": "Retention",
                "page_numbers": [2],
                "excerpt": "Records are retained for seven years.",
            }
        ],
        tool_calls=[],
        abstained=False,
    )
    agent = FakeAgent(expected)

    @asynccontextmanager
    async def test_lifespan(
        server: MCPServer[AgentContext],
    ) -> AsyncIterator[AgentContext]:
        yield AgentContext(agent=cast(Agent, agent))

    server = create_mcp_server(lifespan=test_lifespan)
    async with Client(server) as client:
        result = await client.call_tool(
            "answer_question",
            {"question": expected.question},
        )

    assert agent.questions == [expected.question]
    assert result.structured_content == expected.model_dump(mode="json")
