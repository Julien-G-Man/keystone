import asyncio
import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from sentence_transformers import SentenceTransformer

load_dotenv(Path(__file__).parent.parent / ".env")
logger = logging.getLogger(__name__)


class EmbeddingProvider(ABC):
    
    @abstractmethod
    async def load(self):
        pass  

    @abstractmethod
    async def embed_documents(self, docs: list[str]) -> list[list[float]]:
        pass

    @abstractmethod
    async def embed_query(self, query: str) -> list[float]:
        pass

    @abstractmethod
    async def get_embedding_dimension(self) -> int:
        pass


class OpenAIEmbeddings(EmbeddingProvider):

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dimension: int = 512
    ):
        self._model = model
        self._dimension = dimension
        self._client = None

        self._model_dimensions = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }

        if model not in self._model_dimensions:
            raise ValueError(f"Unsupported embedding model: {model}")

        max_dimension = self._model_dimensions[model]

        if dimension > max_dimension or dimension < 1:
            raise ValueError(
                f"Invalid dimension {dimension} for model {model}"
            )

        if model == "text-embedding-ada-002" and dimension != 1536:
            raise ValueError(
                "text-embedding-ada-002 does not support dimension reduction"
            )

    def load(self):
        if self._client is not None:
            return

        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")

        self._client = AsyncOpenAI(api_key=api_key)

    async def _create_embeddings(self, texts):
        self.load()

        try:
            return await self._client.embeddings.create(
                input=texts,
                model=self._model,
                dimensions=self._dimension
                if self._model.startswith("text-embedding-3")
                else None
            )
        except Exception:
            logger.exception("Embedding generation failed")
            raise

    async def embed_documents(self, docs: list[str]) -> list[list[float]]:
        response = await self._create_embeddings(docs)
        return [item.embedding for item in response.data]

    async def embed_query(self, query: str) -> list[float]:
        response = await self._create_embeddings(query)
        return response.data[0].embedding

    async def get_embedding_dimension(self) -> int:
        return self._dimension

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None


class HuggingFaceEmbeddings(EmbeddingProvider):

    def __init__(
        self,
        model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
        dimension: int = 384
    ):
        self._model_id = model_id
        self._dimension = dimension
        self._model = None

    def load(self):
        if self._model is None:
            self._model = SentenceTransformer(self._model_id)
            logger.info(f"Embedding Provider loaded with {self._model_id}"
                        f"Execution device {self._model.device}")

            actual_dimension = self._model.get_embedding_dimension()

            if actual_dimension != self._dimension:
                raise ValueError(
                    f"Model produces {actual_dimension} dimensions, "
                    f"but {self._dimension} were requested."
                )

    async def embed_documents(self, docs: list[str]) -> list[list[float]]:
        await asyncio.to_thread(self.load)

        embeddings = await asyncio.to_thread(
            self._model.encode_document, docs
        )
        return embeddings.tolist()

    async def embed_query(self, query: str) -> list[float]:
        await asyncio.to_thread(self.load)

        embedding = await asyncio.to_thread(
            self._model.encode_query, query
        )
        return embedding.tolist()

    async def get_embedding_dimension(self) -> int:
        await asyncio.to_thread(self.load)
        return self._dimension