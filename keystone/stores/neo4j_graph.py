from collections.abc import Sequence
from typing import Any

from neo4j import AsyncGraphDatabase

from keystone.ingestion.models import DocumentChunk
from keystone.models import (
    GraphEntity,
    GraphExtraction,
    GraphRelationship,
    SearchResult,
    normalize_entity_name,
)


class Neo4jGraphStore:
    def __init__(
        self,
        uri: str,
        username: str,
        password: str,
        database: str = "neo4j",
    ):
        if not uri or not username or not password:
            raise ValueError("Neo4j URI, username, and password are required")
        self.database = database
        self._driver = AsyncGraphDatabase.driver(
            uri,
            auth=(username, password),
        )

    async def connect(self) -> None:
        await self._driver.verify_connectivity()

    async def initialize(self) -> None:
        constraints = (
            """
            CREATE CONSTRAINT graph_entity_name IF NOT EXISTS
            FOR (entity:GraphEntity)
            REQUIRE entity.normalized_name IS UNIQUE
            """,
            """
            CREATE CONSTRAINT graph_chunk_id IF NOT EXISTS
            FOR (chunk:DocumentChunk)
            REQUIRE chunk.chunk_id IS UNIQUE
            """,
        )
        async with self._driver.session(database=self.database) as session:
            for query in constraints:
                result = await session.run(query)
                await result.consume()

    async def upsert_chunk(
        self,
        chunk: DocumentChunk,
        extraction: GraphExtraction,
    ) -> None:
        entities = self._entities(extraction.entities)
        relationships = self._relationships(extraction.relationships)
        chunk_properties = {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "content": chunk.content,
            "chunk_index": chunk.chunk_index,
            "section": chunk.section,
            "page_numbers": chunk.page_numbers,
        }

        async def write_chunk(transaction) -> None:
            result = await transaction.run(
                """
                MERGE (chunk:DocumentChunk {chunk_id: $chunk_id})
                SET chunk.document_id = $document_id,
                    chunk.content = $content,
                    chunk.chunk_index = $chunk_index,
                    chunk.section = $section,
                    chunk.page_numbers = $page_numbers
                WITH chunk
                OPTIONAL MATCH (:GraphEntity)-[old_mention:MENTIONED_IN]->(chunk)
                WITH chunk, collect(old_mention) AS old_mentions
                FOREACH (mention IN old_mentions | DELETE mention)
                WITH chunk
                OPTIONAL MATCH ()-[old_relation:RELATED_TO {
                    source_chunk_id: $chunk_id
                }]->()
                WITH chunk, collect(old_relation) AS old_relations
                FOREACH (relation IN old_relations | DELETE relation)
                WITH chunk
                UNWIND $entities AS entity
                MERGE (node:GraphEntity {
                    normalized_name: entity.normalized_name
                })
                SET node.name = entity.name,
                    node.entity_type = entity.entity_type
                MERGE (node)-[:MENTIONED_IN]->(chunk)
                """,
                **chunk_properties,
                entities=entities,
            )
            await result.consume()

            if relationships:
                result = await transaction.run(
                    """
                    UNWIND $relationships AS relation
                    MATCH (source:GraphEntity {
                        normalized_name: relation.source_normalized_name
                    })
                    MATCH (target:GraphEntity {
                        normalized_name: relation.target_normalized_name
                    })
                    MERGE (source)-[:RELATED_TO {
                        relation_type: relation.relation_type,
                        source_chunk_id: $chunk_id
                    }]->(target)
                    """,
                    chunk_id=chunk.chunk_id,
                    relationships=relationships,
                )
                await result.consume()

        async with self._driver.session(database=self.database) as session:
            await session.execute_write(write_chunk)

    async def search_entities(
        self,
        entity_names: Sequence[str],
        limit: int = 5,
    ) -> list[SearchResult]:
        if limit < 1:
            raise ValueError("limit must be positive")
        normalized_names = list(
            dict.fromkeys(
                normalize_entity_name(name) for name in entity_names if name.strip()
            )
        )
        if not normalized_names:
            return []

        query = """
        MATCH (entity:GraphEntity)
        WHERE entity.normalized_name IN $entity_names
        CALL {
            WITH entity
            MATCH (entity)-[:MENTIONED_IN]->(chunk:DocumentChunk)
            RETURN chunk, 0 AS hop_count
            UNION
            WITH entity
            MATCH (entity)-[relation:RELATED_TO]-(neighbor:GraphEntity)
            MATCH (chunk:DocumentChunk {
                chunk_id: relation.source_chunk_id
            })
            RETURN chunk, 1 AS hop_count
        }
        WITH chunk, min(hop_count) AS hop_count
        RETURN
            chunk.chunk_id AS chunk_id,
            chunk.content AS content,
            chunk.document_id AS document_id,
            chunk.chunk_index AS chunk_index,
            chunk.section AS section,
            chunk.page_numbers AS page_numbers,
            1.0 / (hop_count + 1) AS score
        ORDER BY hop_count, chunk_id
        LIMIT $limit
        """
        async with self._driver.session(database=self.database) as session:
            result = await session.run(
                query,
                entity_names=normalized_names,
                limit=limit,
            )
            records = [record async for record in result]

        return [
            SearchResult(
                chunk_id=record["chunk_id"],
                content=record["content"],
                score=float(record["score"]),
                payload={
                    "document_id": record["document_id"],
                    "chunk_index": record["chunk_index"],
                    "section": record["section"],
                    "page_numbers": record["page_numbers"] or [],
                    "retrieval_source": "knowledge_graph",
                },
            )
            for record in records
        ]

    @staticmethod
    def _entities(entities: Sequence[GraphEntity]) -> list[dict[str, str]]:
        unique: dict[str, dict[str, str]] = {}
        for entity in entities:
            normalized_name = normalize_entity_name(entity.name)
            unique.setdefault(
                normalized_name,
                {
                    "name": entity.name,
                    "normalized_name": normalized_name,
                    "entity_type": entity.entity_type,
                },
            )
        return list(unique.values())

    @staticmethod
    def _relationships(
        relationships: Sequence[GraphRelationship],
    ) -> list[dict[str, Any]]:
        unique: dict[tuple[str, str, str], dict[str, Any]] = {}
        for relation in relationships:
            source_normalized_name = normalize_entity_name(relation.source_entity)
            target_normalized_name = normalize_entity_name(relation.target_entity)
            relation_type = relation.relation_type.strip()
            key = (
                source_normalized_name,
                relation_type.casefold(),
                target_normalized_name,
            )
            unique.setdefault(
                key,
                {
                    "source_normalized_name": source_normalized_name,
                    "target_normalized_name": target_normalized_name,
                    "relation_type": relation_type,
                },
            )
        return list(unique.values())

    async def close(self) -> None:
        await self._driver.close()
