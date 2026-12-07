import asyncio
import threading
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, Sequence

import psycopg
from psycopg.types.json import Jsonb
from src.ingestion.models import DocumentChunk


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    content: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)


class Reranker(Protocol):
    def predict(self, query: str, documents: Sequence[str]) -> Sequence[float]:
        ...


class VectorPoint(Protocol):
    id: int | str
    score: float
    payload: dict[str, Any] | None


class VectorSearchStore(Protocol):
    async def search(self, query: str, limit: int = 5) -> Sequence[VectorPoint]:
        ...


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
    ):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def predict(self, query: str, documents: Sequence[str]) -> Sequence[float]:
        if not documents:
            return []

        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name)
            scores = self._model.predict([(query, text) for text in documents])

        return [float(score) for score in scores]


class PostgresBM25Store:
    def __init__(self, dsn: str):
        if not dsn:
            raise ValueError("A PostgreSQL DSN is required")
        self.dsn = dsn

    async def initialize(self) -> None:
        async with await psycopg.AsyncConnection.connect(self.dsn) as connection:
            await connection.execute(
                "CREATE EXTENSION IF NOT EXISTS pg_search CASCADE"
            )
            await connection.execute(
                """
                CREATE TABLE IF NOT EXISTS context_chunks (
                    chunk_id text PRIMARY KEY,
                    document_id text NOT NULL,
                    chunk_index integer NOT NULL,
                    content text NOT NULL,
                    section text,
                    page_numbers integer[] NOT NULL DEFAULT '{}',
                    metadata jsonb NOT NULL DEFAULT '{}'::jsonb
                )
                """
            )
            await connection.execute(
                """
                CREATE INDEX IF NOT EXISTS context_chunks_bm25_idx
                ON context_chunks USING paradedb (chunk_id, content)
                """
            )

    async def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        if not chunks:
            return

        rows = [
            (
                chunk.chunk_id,
                chunk.document_id,
                chunk.chunk_index,
                chunk.content,
                chunk.section,
                chunk.page_numbers,
                Jsonb(chunk.metadata),
            )
            for chunk in chunks
        ]

        async with await psycopg.AsyncConnection.connect(self.dsn) as connection:
            async with connection.cursor() as cursor:
                await cursor.executemany(
                    """
                    INSERT INTO context_chunks (
                        chunk_id, document_id, chunk_index, content,
                        section, page_numbers, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        document_id = EXCLUDED.document_id,
                        chunk_index = EXCLUDED.chunk_index,
                        content = EXCLUDED.content,
                        section = EXCLUDED.section,
                        page_numbers = EXCLUDED.page_numbers,
                        metadata = EXCLUDED.metadata
                    """,
                    rows,
                )

    async def search(self, query: str, limit: int = 30) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Search query must not be empty")
        if limit < 1:
            raise ValueError("Search limit must be positive")

        async with await psycopg.AsyncConnection.connect(self.dsn) as connection:
            async with connection.cursor() as cursor:
                await cursor.execute(
                    """
                    SELECT
                        chunk_id, document_id, chunk_index, content,
                        section, page_numbers, metadata,
                        pdb.score(chunk_id) AS score
                    FROM context_chunks
                    WHERE content ||| %s
                    ORDER BY score DESC, chunk_id
                    LIMIT %s
                    """,
                    (query, limit),
                )
                rows = await cursor.fetchall()

        return [
            SearchResult(
                chunk_id=row[0],
                content=row[3],
                score=float(row[7]),
                payload={
                    "document_id": row[1],
                    "chunk_index": row[2],
                    "section": row[4],
                    "page_numbers": row[5],
                    "metadata": row[6],
                },
            )
            for row in rows
        ]


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[SearchResult]],
    rank_constant: int = 60,
) -> list[SearchResult]:
    if rank_constant < 1:
        raise ValueError("rank_constant must be positive")

    fused: dict[str, SearchResult] = {}
    for results in result_lists:
        seen: set[str] = set()
        for rank, result in enumerate(results, start=1):
            if result.chunk_id in seen:
                continue
            seen.add(result.chunk_id)
            contribution = 1.0 / (rank_constant + rank)
            existing = fused.get(result.chunk_id)
            if existing is None:
                fused[result.chunk_id] = replace(result, score=contribution)
            else:
                fused[result.chunk_id] = replace(
                    existing,
                    score=existing.score + contribution,
                )

    return sorted(
        fused.values(),
        key=lambda result: (-result.score, result.chunk_id),
    )


class HybridSearcher:
    def __init__(
        self,
        vector_store: VectorSearchStore,
        bm25_store: PostgresBM25Store,
        reranker: Reranker | None = None,
    ):
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.reranker = reranker or CrossEncoderReranker()

    async def search(
        self,
        query: str,
        limit: int = 5,
        candidate_limit: int = 30,
    ) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Search query must not be empty")
        if limit < 1:
            raise ValueError("Search limit must be positive")
        if candidate_limit < limit:
            raise ValueError("candidate_limit must be at least limit")

        lexical_results, vector_points = await asyncio.gather(
            self.bm25_store.search(query, candidate_limit),
            self.vector_store.search(query, candidate_limit),
        )

        vector_results = []
        for point in vector_points:
            payload = point.payload
            if not isinstance(payload, dict) or not isinstance(
                payload.get("content"), str
            ):
                raise ValueError(
                    f"Qdrant point {point.id} is missing its content payload"
                )
            vector_results.append(
                SearchResult(
                    chunk_id=str(point.id),
                    content=payload["content"],
                    score=float(point.score),
                    payload=payload,
                )
            )

        candidates = reciprocal_rank_fusion(
            [lexical_results, vector_results]
        )[:candidate_limit]
        if not candidates:
            return []

        scores = await asyncio.to_thread(
            self.reranker.predict,
            query,
            [result.content for result in candidates],
        )
        if len(scores) != len(candidates):
            raise ValueError("Reranker must return one score per candidate")

        reranked = [
            replace(result, score=float(score))
            for result, score in zip(candidates, scores)
        ]
        return sorted(
            reranked,
            key=lambda result: (-result.score, result.chunk_id),
        )[:limit]
