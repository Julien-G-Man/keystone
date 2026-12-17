import asyncio
import threading
from collections.abc import Sequence
from typing import Any, Protocol

from keystone.models import SearchResult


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


class BM25SearchStore(Protocol):
    async def search(self, query: str, limit: int = 30) -> Sequence[SearchResult]:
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
                fused[result.chunk_id] = result.model_copy(
                    update={"score": contribution}
                )
            else:
                fused[result.chunk_id] = existing.model_copy(
                    update={"score": existing.score + contribution}
                )

    return sorted(
        fused.values(),
        key=lambda result: (-result.score, result.chunk_id),
    )


class HybridSearcher:
    def __init__(
        self,
        vector_store: VectorSearchStore,
        bm25_store: BM25SearchStore,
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
                raise TypeError(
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
            result.model_copy(update={"score": float(score)})
            for result, score in zip(candidates, scores)
        ]
        return sorted(
            reranked,
            key=lambda result: (-result.score, result.chunk_id),
        )[:limit]
