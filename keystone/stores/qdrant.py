import logging
from typing import Sequence

from qdrant_client import AsyncQdrantClient, models
from keystone.embeddings import EmbeddingProvider
from keystone.ingestion.models import DocumentChunk

logger = logging.getLogger(__name__)


class QdrantStore:

    def __init__(
        self,
        embedder: EmbeddingProvider,
        url: str = "http://localhost:6333",
        collection_name: str = "knowledge_base"
    ):
        self.embedder = embedder
        self._url = url
        self._collection_name = collection_name
        self._client = None

    async def connect(self):
        if self._client is None:
            self._client = AsyncQdrantClient(url=self._url)

        # Verify that Qdrant is reachable.
        await self._client.get_collections()
        logger.info("Connected to Qdrant")
        
        

    async def create_collection(self):
        exists = await self._client.collection_exists(
            collection_name=self._collection_name
        )

        if exists:
            logger.info(f"Collection '{self._collection_name}' already exists")
            return

        dimension = await self.embedder.get_embedding_dimension()

        await self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config=models.VectorParams(
                size=dimension,
                distance=models.Distance.COSINE
            )
        )

        logger.info(
            f"Created collection '{self._collection_name}' "
            f"with dimension {dimension}"
        )
        
    def build_point(self, id, vector, payload):
        return models.PointStruct(
                id=id, 
                vector=vector,
                payload=payload
            )
    
    async def add_vectors(self, points):
        qdrant_points = [
            self.build_point(idx, vector, documents) 
            for idx, vector, documents in points
        ]
        await self._client.upsert(
            collection_name=self._collection_name,
            points=qdrant_points,
            wait=True,
        )

    async def add_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ):
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding")

        points = [
            (
                chunk.chunk_id,
                vector,
                {
                    "document_id": chunk.document_id,
                    "content": chunk.content,
                    "chunk_index": chunk.chunk_index,
                    "section": chunk.section,
                    "page_numbers": chunk.page_numbers,
                    "metadata": chunk.metadata,
                },
            )
            for chunk, vector in zip(chunks, embeddings)
        ]
        await self.add_vectors(points)
    
    async def add_documents(self, documents: list[dict]):
        texts = [document["text"] for document in documents]
        vectors = await self.embedder.embed_documents(texts)
        
        points = [
            (
                document["id"], vector,
                {
                    key: value 
                    for key, value in document.items() 
                    if key!= "id"
                }
            ) for document, vector in zip(documents, vectors)
        ]
        
        await self.add_vectors(points)
        
    async def search(self, query: str, limit: int = 5):
        query_vector = await self.embedder.embed_query(query)
        
        response = await self._client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True
        )
        return response.points
    
    async def close(self):
        if self._client is not None:
            await self._client.close()
            self._client = None
    
    