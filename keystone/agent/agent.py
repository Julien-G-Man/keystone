from keystone.agent.finalize import AnswerFinalizer
from keystone.agent.runtime import build_agent_graph
from keystone.agent.tools import build_search_tools
from keystone.knowledge_graph.retrieval import GraphRetriever
from keystone.models import AgentResponse
from keystone.rag.chat_models import StructuredChatModel
from keystone.rag.retrieval import HybridSearcher


class Agent:
    def __init__(
        self,
        *,
        model: StructuredChatModel,
        hybrid_searcher: HybridSearcher,
        graph_retriever: GraphRetriever,
        max_iterations: int = 5,
        result_limit: int = 5,
        candidate_limit: int = 30,
    ):
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if result_limit < 1:
            raise ValueError("result_limit must be positive")
        if candidate_limit < result_limit:
            raise ValueError("candidate_limit must be at least result_limit")

        self.max_iterations = max_iterations
        self.tools = build_search_tools(
            hybrid_searcher,
            graph_retriever,
            result_limit,
            candidate_limit,
        )
        self._graph = build_agent_graph(
            model=model,
            tools=self.tools,
            max_iterations=max_iterations,
            finalizer=AnswerFinalizer(model),
        )

    async def answer(self, question: str) -> AgentResponse:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")

        result = await self._graph.ainvoke(
            {
                "question": question,
                "messages": [],
                "previous_steps": [],
                "evidence_by_id": {},
                "tool_calls": [],
                "attempted_calls": set(),
                "decision_count": 0,
                "decision": None,
                "response": None,
            },
            config={"recursion_limit": self.max_iterations * 3 + 2},
        )
        response = result["response"]
        if response is None:
            raise RuntimeError("Agent runtime returned no response")
        return response
