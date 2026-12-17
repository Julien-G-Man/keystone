import json

from langchain_core.tools import BaseTool, tool
from keystone.knowledge_graph.retrieval import GraphRetriever
from keystone.rag.retrieval import HybridSearcher


def build_search_tools(
    hybrid_searcher: HybridSearcher,
    graph_retriever: GraphRetriever,
    result_limit: int,
    candidate_limit: int,
) -> list[BaseTool]:
    @tool(
        "hybrid_search",
        description=(
            "Search indexed documents using BM25 keyword search and vector "
            "search fused and reranked together. Input: query."
        ),
    )
    async def hybrid_search(query: str) -> str:
        results = await hybrid_searcher.search(
            query,
            limit=result_limit,
            candidate_limit=candidate_limit,
        )
        return json.dumps(
            [result.model_dump(mode="json") for result in results],
            ensure_ascii=False,
        )

    @tool(
        "knowledge_graph_search",
        description=(
            "Search the knowledge graph for entity and relationship "
            "evidence, returning source chunks. Input: query."
        ),
    )
    async def knowledge_graph_search(query: str) -> str:
        response = await graph_retriever.search(query, limit=result_limit)
        return json.dumps(
            [
                result.model_dump(mode="json")
                for result in response.results
            ],
            ensure_ascii=False,
        )

    return [hybrid_search, knowledge_graph_search]
