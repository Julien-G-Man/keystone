from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from redis.asyncio import Redis

from keystone.agent.agent import Agent
from keystone.api.agent import router as agent_router
from keystone.api.graph import router as graph_router
from keystone.api.ingestion import router as ingestion_router
from keystone.api.memory import router as memory_router
from keystone.api.rag import router as rag_router
from keystone.embeddings import EmbeddingProvider, HuggingFaceEmbeddings, OpenAIEmbeddings
from keystone.ingestion.chunking import (
    RecursiveChunker,
    SemanticChunker,
    StructuralChunker,
)
from keystone.ingestion.parsing import DocumentParser
from keystone.ingestion.pipeline import Ingester
from keystone.knowledge_graph.indexer import KnowledgeGraphIndexer
from keystone.knowledge_graph.retrieval import GraphRetriever
from keystone.memory.service import MemoryService
from keystone.rag.agentic_rag import AgenticRAG
from keystone.rag.chat_models import (
    OllamaStructuredChatModel,
    OpenAIStructuredChatModel,
)
from keystone.rag.retrieval import HybridSearcher
from keystone.settings import Settings
from keystone.stores.neo4j_graph import Neo4jGraphStore
from keystone.stores.pgvector_memory import PgVectorMemoryStore
from keystone.stores.postgres_bm25 import PostgresBM25Store
from keystone.stores.qdrant import QdrantStore
from keystone.stores.redis_sessions import RedisSessionStore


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
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")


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

            bm25_store = PostgresBM25Store(app_settings.postgres_connection_string())
            embedding_dimension = await embedder.get_embedding_dimension()
            pgvector_store = PgVectorMemoryStore(
                app_settings.postgres_connection_string(),
                embedding_dimension,
            )
            redis_client = Redis.from_url(
                app_settings.redis_url,
                decode_responses=True,
            )
            session_store = RedisSessionStore(
                redis_client,
                ttl_seconds=app_settings.redis_session_ttl_seconds,
                max_turns=app_settings.memory_max_turns,
            )
            cleanup.push_async_callback(session_store.close)
            graph_store = Neo4jGraphStore(
                uri=app_settings.neo4j_uri,
                username=app_settings.neo4j_user,
                password=app_settings.neo4j_auth_password(),
            )
            cleanup.push_async_callback(graph_store.close)

            await vector_store.connect()
            await vector_store.create_collection()
            await bm25_store.initialize()
            await pgvector_store.initialize()
            await redis_client.ping()
            await graph_store.connect()
            await graph_store.initialize()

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
                graph_indexer=KnowledgeGraphIndexer(chat_model, graph_store),
            )
            hybrid_searcher = HybridSearcher(vector_store, bm25_store)
            app.state.agentic_rag = AgenticRAG(
                searcher=hybrid_searcher,
                model=chat_model,
            )
            app.state.memory_service = MemoryService(
                session_store=session_store,
                vector_store=pgvector_store,
                embedding_provider=embedder,
                chat_model=chat_model,
                summary_interval_turns=(
                    app_settings.memory_summary_interval_turns
                ),
            )
            app.state.graph_retriever = GraphRetriever(chat_model, graph_store)
            app.state.agent = Agent(
                model=chat_model,
                hybrid_searcher=hybrid_searcher,
                graph_retriever=app.state.graph_retriever,
            )

            yield

            del app.state.ingester
            del app.state.agentic_rag
            del app.state.memory_service
            del app.state.graph_retriever
            del app.state.agent

    app = FastAPI(lifespan=lifespan)
    app.include_router(ingestion_router)
    app.include_router(rag_router)
    app.include_router(memory_router)
    app.include_router(graph_router)
    app.include_router(agent_router)
    return app


app = create_app()
