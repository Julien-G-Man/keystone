from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from pydantic import Field
from keystone.agent.agent import Agent
from keystone.models import AgentResponse


@dataclass
class AgentContext:
    agent: Agent


AgentServerLifespan = Callable[
    [MCPServer[AgentContext]],
    AbstractAsyncContextManager[AgentContext],
]


@asynccontextmanager
async def _application_lifespan(
    server: MCPServer[AgentContext],
) -> AsyncIterator[AgentContext]:
    from keystone.main import create_app

    app = create_app()
    async with app.router.lifespan_context(app):
        yield AgentContext(agent=app.state.agent)


def create_mcp_server(
    lifespan: AgentServerLifespan = _application_lifespan,
) -> MCPServer[AgentContext]:
    server = MCPServer(
        "Enterprise Knowledge Agent",
        instructions=(
            "Answer questions using the Enterprise Knowledge Agent. "
            "The answer includes verified claims and citations when evidence "
            "is available. If evidence is insufficient, the Agent abstains."
        ),
        lifespan=lifespan,
    )

    @server.tool()
    async def answer_question(
        question: Annotated[
            str,
            Field(
                min_length=1,
                max_length=4_000,
                description="Question to answer from the indexed knowledge base.",
            ),
        ],
        ctx: Context[AgentContext],
    ) -> AgentResponse:
        """Answer a question using the knowledge base and cite source evidence."""
        return await ctx.request_context.lifespan_context.agent.answer(question)

    return server


mcp = create_mcp_server()


if __name__ == "__main__":
    mcp.run()
