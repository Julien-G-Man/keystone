from typing import Protocol

from keystone.models import GraphQueryEntities, GraphSearchResponse, SearchResult
from keystone.prompts import (
    GRAPH_QUERY_ENTITIES_SYSTEM_PROMPT,
    build_graph_query_entities_user_prompt,
)
from keystone.rag.chat_models import StructuredChatModel


class GraphEvidenceStore(Protocol):
    async def search_entities(
        self,
        entity_names: list[str],
        limit: int = 5,
    ) -> list[SearchResult]: ...


class GraphRetriever:
    def __init__(
        self,
        model: StructuredChatModel,
        graph_store: GraphEvidenceStore,
    ):
        self.model = model
        self.graph_store = graph_store

    async def search(
        self,
        question: str,
        limit: int = 5,
    ) -> GraphSearchResponse:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")
        if limit < 1:
            raise ValueError("limit must be positive")

        entity_query = await self.model.complete(
            system_prompt=GRAPH_QUERY_ENTITIES_SYSTEM_PROMPT,
            user_prompt=build_graph_query_entities_user_prompt(question),
            response_model=GraphQueryEntities,
        )
        entity_query = GraphQueryEntities.model_validate(entity_query)
        results = (
            await self.graph_store.search_entities(
                entity_query.entity_names,
                limit,
            )
            if entity_query.entity_names
            else []
        )
        return GraphSearchResponse(
            question=question,
            entity_names=entity_query.entity_names,
            results=results,
        )
