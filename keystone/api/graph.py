from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from keystone.knowledge_graph.retrieval import GraphRetriever
from keystone.models import GraphSearchRequest, GraphSearchResponse

router = APIRouter()


def get_graph_retriever(request: Request) -> GraphRetriever:
    graph_retriever = getattr(request.app.state, "graph_retriever", None)
    if graph_retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Knowledge graph retrieval is not configured",
        )
    return graph_retriever


@router.post("/graph/search", response_model=GraphSearchResponse)
async def search_knowledge_graph(
    body: GraphSearchRequest,
    graph_retriever: Annotated[
        GraphRetriever,
        Depends(get_graph_retriever),
    ],
) -> GraphSearchResponse:
    return await graph_retriever.search(body.question, body.limit)
