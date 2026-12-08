from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from src.embeddings import EmbeddingProvider, HuggingFaceEmbeddings, OpenAIEmbeddings
from src.ingestion.chunking import (
    RecursiveChunker,
    SemanticChunker,
    StructuralChunker,
)
from src.ingestion.parsing import DocumentParser
from src.ingestion.pipeline import Ingester
from src.ingestion.router import router as ingestion_router
from src.rag.agentic_rag import AgenticRAG
from src.rag.chat_models import (
    OllamaStructuredChatModel,
    OpenAIStructuredChatModel,
)
from src.rag.retrieval import HybridSearcher
from src.rag.router import router as rag_router
from src.settings import Settings
from src.stores.postgres_bm25 import PostgresBM25Store
from src.stores.qdrant import QdrantStore


def _embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "huggingface":
        return HuggingFaceEmbeddings(
            model_id=(
                settings.embedding_model
                or "sentence-transformers/all-MiniLM-L6-v2"
            ),
            dimension=(
                settings.embedding_dimension
                if settings.embedding_dimension is not None
                else 384
            ),
        )
    if settings.embedding_provider == "openai":
        return OpenAIEmbeddings(
            model=settings.embedding_model or "text-embedding-3-small",
            dimension=(
                settings.embedding_dimension
                if settings.embedding_dimension is not None
                else 512
            ),
        )
    raise ValueError(
        f"Unsupported embedding provider: {settings.embedding_provider}"
    )


def _chat_model(
    settings: Settings,
) -> OllamaStructuredChatModel | OpenAIStructuredChatModel:
    if settings.chat_provider == "ollama":
        return OllamaStructuredChatModel(
            model=settings.chat_model or "llama3.2",
            base_url=settings.ollama_base_url,
        )
    if settings.chat_provider == "openai":
        return OpenAIStructuredChatModel(
            model=settings.chat_model or "gpt-4o-mini",
        )
    raise ValueError(f"Unsupported chat provider: {settings.chat_provider}")


def create_app(settings: Settings | None = None) -> FastAPI:
    app_settings = settings or Settings.from_environment()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as cleanup:
            embedder = _embedding_provider(app_settings)
            if isinstance(embedder, OpenAIEmbeddings):
                cleanup.push_async_callback(embedder.close)

            chat_model = _chat_model(app_settings)
            cleanup.push_async_callback(chat_model.close)

            vector_store = QdrantStore(
                embedder=embedder,
                url=app_settings.qdrant_url,
                collection_name=app_settings.qdrant_collection,
            )
            cleanup.push_async_callback(vector_store.close)

            bm25_store = PostgresBM25Store(
                app_settings.postgres_connection_string()
            )
            await vector_store.connect()
            await vector_store.create_collection()
            await bm25_store.initialize()

            chunkers = {
                "structural": StructuralChunker(),
                "recursive": RecursiveChunker(),
                "semantic": SemanticChunker(embedder),
            }
            app.state.ingester = Ingester(
                parser=DocumentParser(),
                chunkers=chunkers,
                embedding_provider=embedder,
                vector_store=vector_store,
                bm25_store=bm25_store,
            )
            app.state.agentic_rag = AgenticRAG(
                searcher=HybridSearcher(vector_store, bm25_store),
                model=chat_model,
            )

            yield

            del app.state.ingester
            del app.state.agentic_rag

    app = FastAPI(lifespan=lifespan)
    app.include_router(ingestion_router)
    app.include_router(rag_router)
    return app


app = create_app()