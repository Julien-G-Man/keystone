# Keystone Architecture

## 1. Overview

Keystone is an evidence-grounded knowledge system for AI applications and agents. It converts documents into searchable chunks, indexes those chunks across lexical, vector, and graph stores, and generates responses that cite source material.

The system has two answer paths:

- **Agentic RAG** searches the hybrid document indexes, iteratively assesses evidence, drafts claims, and verifies those claims against cited chunks.
- **LangGraph agent** gives a structured chat model bounded access to hybrid search and knowledge-graph search, then verifies its proposed claims.

Keystone also exposes a separate conversation-memory service. It stores recent turns in Redis and periodically replaces session-scoped summaries and facts in PostgreSQL with pgvector.

## 2. Goals and Constraints

### Goals

- Retrieve evidence from unstructured documents.
- Combine exact lexical matching, semantic similarity, and relationship-aware graph retrieval.
- Preserve source provenance in every answer.
- Abstain when retrieved evidence does not support an answer.
- Keep interfaces and runtime components replaceable through small Python protocols and store classes.
- Support Hugging Face/Sentence Transformers or OpenAI for embeddings and Ollama or OpenAI for structured chat.

### Constraints

- The application is implemented as a Python FastAPI process.
- The agent runtime is bounded by LangGraph and a maximum decision count.
- HTTP callers supply user and session identifiers for memory operations.
- Store-specific implementations are initialized during the FastAPI lifespan.
- The current system is not tenant-isolated and has no authentication or authorization layer.
- MCP is a local stdio interface in the current implementation.

## 3. System Context

```mermaid
flowchart LR
    Caller[Client, application, or AI agent]
    Operator[Developer or operator]

    subgraph Keystone
        API[FastAPI HTTP API]
        MCP[MCP stdio server]
        Runtime[Ingestion, retrieval, agent, and memory services]
    end

    subgraph DataStores[External data stores]
        Postgres[(PostgreSQL)]
        ParadeDB[(ParadeDB BM25)]
        PgVector[(pgvector)]
        Qdrant[(Qdrant)]
        Neo4j[(Neo4j)]
        Redis[(Redis)]
    end

    subgraph Models[Model providers]
        Embeddings[Embedding provider]
        Chat[Ollama or OpenAI]
    end

    Caller --> API
    Caller --> MCP
    Operator --> Keystone
    API --> Runtime
    MCP --> Runtime
    Runtime --> DataStores
    Runtime --> Models
```

PostgreSQL serves two roles: ParadeDB/`pg_search` indexes BM25 chunks, while PostgreSQL with the pgvector extension stores long-term memory embeddings. These can use the same configured database but have separate schemas.

## 4. Container and Deployment View

The application has one primary Python deployment unit, `keystone.main:create_app`, with the following interface containers:

| Component | Purpose |
|---|---|
| FastAPI application | Hosts document, RAG, graph, memory, and agent HTTP endpoints |
| Uvicorn process | Runs the FastAPI application; `run.py` starts it on port 8000 |
| MCP server | Runs Keystone's Agent as a local stdio MCP tool |
| PostgreSQL/ParadeDB | Stores BM25 document chunks and indexes them for lexical search |
| PostgreSQL/pgvector | Stores session-scoped summaries and facts |
| Qdrant | Stores dense document-chunk embeddings |
| Neo4j | Stores graph entities, relationships, and source-chunk links |
| Redis | Stores bounded short-term conversation history |

The MCP server and FastAPI application each create their own application lifespan and their own service instances. They share external stores and model configuration, not in-process memory.

## 5. Application Composition

`keystone/main.py` is the composition root. During startup it resolves environment settings, creates the embedding and chat providers, connects external stores, initializes schemas/indexes, and registers stateful services on `app.state`.

```mermaid
flowchart TD
    Settings[Settings]
    Embedder[EmbeddingProvider]
    Chat[StructuredChatModel]

    subgraph Stores
        Vector[QdrantStore]
        BM25[PostgresBM25Store]
        Graph[Neo4jGraphStore]
        Memories[PgVectorMemoryStore]
        Sessions[RedisSessionStore]
    end

    subgraph Services
        Ingest[Ingester]
        Hybrid[HybridSearcher]
        GraphRAG[GraphRetriever]
        Agentic[AgenticRAG]
        Agent[LangGraph Agent]
        Memory[MemoryService]
    end

    Settings --> Embedder
    Settings --> Chat
    Settings --> Stores
    Embedder --> Vector
    Embedder --> Memories
    Embedder --> Ingest
    Chat --> Ingest
    Chat --> Agentic
    Chat --> Agent
    Chat --> Memory
    Chat --> GraphRAG
    Vector --> Hybrid
    BM25 --> Hybrid
    Hybrid --> Agentic
    Hybrid --> Agent
    Graph --> GraphRAG
    GraphRAG --> Agent
    Sessions --> Memory
    Memories --> Memory
```

FastAPI dependencies retrieve these services from `app.state`. Startup and shutdown callbacks ensure the application closes external clients and removes state after the lifespan ends.

## 6. Core Components

### 6.1 Document Ingestion

`Ingester` coordinates parsing, chunking, embedding, and indexing:

1. `DocumentParser` sends the uploaded file to Docling and returns a Markdown representation, source metadata, and the raw Docling document.
2. The selected chunker creates `DocumentChunk` values:
   - **Structural:** uses document structure, section headings, element types, and page provenance.
   - **Recursive:** recursively splits text around paragraphs, lines, sentences, and token limits.
   - **Semantic:** splits sentences using embedding similarity and token limits.
3. The embedding provider generates one vector per chunk.
4. The chunks and embeddings are written to Qdrant.
5. Chunk rows are upserted into PostgreSQL for BM25 search.
6. If configured, the knowledge-graph indexer extracts entities and relationships and writes them to Neo4j.

The ingester runs parsing in a worker thread, performs asynchronous indexing, and returns a document ID and chunk count. The upload path is removed after ingestion completes or fails.

### 6.2 Hybrid Retrieval

`HybridSearcher` executes a lexical and a vector search concurrently.

- PostgreSQL/ParadeDB searches the `context_chunks` table with BM25 and returns chunk payloads.
- Qdrant searches the configured dense-vector collection and returns chunk payloads.
- Reciprocal Rank Fusion combines both ranked result lists using the reciprocal of `60 + rank`.
- A cross-encoder reranks the fused candidates and the top `limit` results are returned.

The reranker is lazily loaded and thread-safe. Both search backends use the same chunk IDs and source metadata so fused results remain traceable.

### 6.3 Knowledge-Graph Retrieval

During ingestion, a structured chat model extracts graph entities and relationships from every chunk. The Neo4j store:

- Uniquely keys entities by normalized name.
- Links entities to source `DocumentChunk` nodes with `MENTIONED_IN`.
- Links entities with chunk-scoped `RELATED_TO` relationships.
- Removes prior entity mentions and relationships belonging to the same chunk before rebuilding them.

At query time, the graph retriever asks the chat model to identify relevant entity names. Neo4j then returns direct mention chunks and neighboring relationship chunks, ranked with direct mentions ahead of one-hop evidence.

### 6.4 Agentic RAG

`AgenticRAG` implements a bounded, evidence-first answer loop:

1. Search with the original question.
2. Ask the chat model to identify relevant chunk IDs and whether evidence is sufficient.
3. Optionally issue one follow-up query.
4. Draft concise answer claims with explicit citation IDs.
5. Ask the chat model to review each claim against only its cited chunks.
6. Include only supported claims and their citations.

The implementation allows up to three search rounds and stops on repeated queries or sufficient evidence. If no claim is supported, it returns an abstention response.

### 6.5 LangGraph Agent

`Agent` exposes two tools:

- `hybrid_search`
- `knowledge_graph_search`

The LangGraph workflow maintains question, prior observations, evidence, tool calls, attempted calls, and decision count in `AgentState`. For each decision, the model either:

- requests a tool call with a query, or
- proposes final claims.

Tool calls are recorded, their chunk results are merged by chunk ID, and the sources are tracked in the evidence payload. Repeating the same tool/query pair is rejected. The default limit is five decisions; reaching the limit raises an execution error rather than fabricating a result.

`AnswerFinalizer` validates every citation against evidence actually collected by the tools. Each claim is reviewed against cited content. Unsupported and uncertain claims are removed, and a response abstains if no verified claims remain.

### 6.6 Memory

`MemoryService` separates short-term and long-term memory.

**Short-term memory**

- Redis stores user-message and assistant-message pairs in a session-specific list.
- Each turn pair increments a session count.
- The list is capped at twice `memory_max_turns`.
- Session keys expire after `redis_session_ttl_seconds`.
- Redis keys are hashed from the caller-provided user and session IDs.

**Long-term memory**

- After the configured summary interval, the service sends recent turns and existing session memories to the structured chat model.
- The model returns a session summary and durable facts.
- The pgvector store replaces all existing memories for that user/session pair.
- Recall combines recent Redis turns with pgvector cosine-similarity results for the caller's query.

Long-term memory search is currently user-scoped, but session ID is stored in each memory record and not used as a filter in recall. Session replacement is scoped by both user and session.

## 7. Interfaces

### 7.1 HTTP API

| Endpoint | Service |
|---|---|
| `POST /documents/ingest` | Parse, chunk, embed, and index an uploaded document |
| `POST /answer` | Run the bounded Agentic RAG loop |
| `POST /agent/answer` | Run the LangGraph tool-using agent |
| `POST /graph/search` | Extract query entities and retrieve graph-linked chunks |
| `POST /memory/turns` | Append a conversation turn and optionally summarize it |
| `POST /memory/recall` | Retrieve recent turns and semantically similar memories |

The API uses Pydantic request and response models with strict extra-field rejection. Input validation is enforced for question and memory text lengths, graph limits, and memory recall limits.

There is no HTTP authentication or authorization middleware. The API is therefore suitable for trusted networks and development, not tenant-sensitive production deployments, without additional controls.

### 7.2 MCP Interface

The MCP server exposes `answer_question` through local stdio transport. It:

- creates the FastAPI application lifespan,
- obtains the LangGraph `Agent` service,
- validates question length,
- delegates to `Agent.answer`,
- returns structured claims, citations, tool calls, and abstention status.

The MCP transport should remain trusted/local until authentication and authorization are added.

## 8. Runtime and Data Flows

### Document Ingestion

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant Ingester
    participant Embedder
    participant Qdrant
    participant PostgreSQL
    participant Neo4j

    Client->>API: Upload document and chunk strategy
    API->>Ingester: ingest(file_path, strategy)
    Ingester->>Ingester: Parse and chunk document
    Ingester->>Embedder: Embed chunk text
    Embedder-->>Ingester: Chunk vectors
    Ingester->>Qdrant: Upsert vector points
    Ingester->>PostgreSQL: Upsert BM25 chunk rows
    Ingester->>Neo4j: Extract and upsert graph data
    Ingester-->>API: document_id and chunk count
    API-->>Client: IngestionResult
```

### Agent Answer

```mermaid
sequenceDiagram
    participant Client
    participant Agent
    participant Model
    participant Hybrid
    participant Graph
    participant Finalizer

    Client->>Agent: Question
    loop Bounded decisions
        Agent->>Model: Structured AgentDecision
        alt tool_call
            Agent->>Hybrid or Graph: Search(query)
            Hybrid or Graph-->>Agent: SearchResult list
        else final
            Agent->>Finalizer: Proposed claims and evidence
        end
    end
    Finalizer->>Model: Verify each claim
    Finalizer-->>Agent: Verified claims or abstention
    Agent-->>Client: AgentResponse
```

## 9. Data Model and Provenance

The system represents evidence primarily as `SearchResult` values:

- `chunk_id`: stable identifier for the source chunk
- `content`: searchable chunk text
- `score`: backend or reranking score
- `payload`: document ID, chunk index, section, pages, metadata, and retrieval sources

The final answer contracts use the evidence's `chunk_id` to build `RAGCitation` values containing document metadata and an excerpt. Citations are only included for verified claims.

Graph nodes retain document and chunk identifiers so a graph result can be converted back into ordinary source evidence. Qdrant and PostgreSQL payloads preserve overlapping document and chunk metadata to support tracing and deduplicated fusion.

## 10. Configuration

Configuration is centralized in `keystone/settings.py` and loaded from environment variables and `.env`.

| Area | Important settings |
|---|---|
| PostgreSQL | DSN or host, port, database, user, and password |
| Embeddings | Hugging Face or OpenAI provider, model, and dimension |
| Chat | Ollama or OpenAI provider and model |
| Ollama | Base URL |
| Qdrant | URL and collection name |
| Redis | URL, session TTL, maximum turns |
| Neo4j | URI, user, and password |
| Memory | Long-term summary interval |

The settings model forbids unknown fields and validates positive ports, dimensions, Redis limits, and memory intervals. PostgreSQL and Neo4j credentials are resolved through Pydantic secret values.

An embedding dimension must be consistent across Qdrant, pgvector, and the selected embedding model. PostgreSQL memory uses `vector` up to 2,000 dimensions and `halfvec` above 2,000.

## 11. Architectural Decisions

### 11.1 Multiple retrieval mechanisms

Lexical, semantic, and graph retrieval are separated into independent stores and fused or selected according to the request path. This avoids making one search model authoritative and gives the agent a choice of search strategies.

### 11.2 Reciprocal Rank Fusion

Hybrid retrieval uses RRF instead of combining raw BM25 and vector scores. RRF is scale-independent and prevents either backend's score distribution from dominating the merge.

### 11.3 Cross-encoder reranking

RRF produces candidates but does not model query-to-document relevance deeply. The lazy cross-encoder reranks candidates for stronger final ordering.

### 11.4 Claim-level verification

The answer does not accept model text merely because a model produced it. Every final claim is reviewed against its cited evidence, and unsupported or uncertain claims are excluded.

### 11.5 Explicit bounded workflows

Both RAG implementations bound retrieval and decision count. This limits cost and prevents unconstrained tool loops. Tool and query duplicates are rejected rather than reissued.

### 11.6 Protocol-oriented store boundaries

Core components depend on narrow protocols instead of all concrete database clients. This supports testing and replacement of stores while keeping external infrastructure out of core orchestration logic.

## 12. Failure and Consistency Semantics

- Store initialization failures prevent the application lifespan from completing.
- Individual ingestion writes are not transactional across Qdrant, PostgreSQL, and Neo4j.
- A failed graph index operation can leave document chunks indexed in lexical/vector stores while graph indexing is incomplete.
- A chunk upsert in Neo4j replaces prior mentions and relationships for that chunk, but ingestion has no global reindex/rollback workflow.
- Redis and pgvector memory writes are independent. A session turn is first appended to Redis; summarization may subsequently fail without removing the turn.
- pgvector session-memory replacement deletes existing records before inserting replacement records. It should be treated as a consistency boundary and may need an explicit transaction in future revisions.
- API calls do not currently retry external store or model operations.
- The Agent raises on an iteration limit or repeated tool call instead of returning a successful-looking partial answer.

## 13. Security and Trust Boundaries

The present implementation has the following boundaries:

- no HTTP authentication or authorization;
- caller-provided `user_id` and `session_id` without an authenticated identity;
- shared document, graph, BM25, vector, and memory namespaces without tenant isolation;
- long-term memory recall by user but not session;
- local MCP stdio transport rather than an authenticated remote transport;
- environment-loaded model and database credentials;
- no document classification, malware scanning, redaction, or data-retention policy;
- no audit log for document ingestion, retrieval, or answers.

Before production deployment, these areas require explicit implementation: authenticated principals, authorization for documents and graph evidence, tenant-scoped identifiers and metadata, secrets management, MCP transport security, and audit logging.

## 14. Scalability and Reliability

### Horizontal Scaling

FastAPI can be replicated, but every replica should connect to shared PostgreSQL, Qdrant, Neo4j, and Redis services. Agent decisions and tool calls do not require local state, while memory keys and records are externally stored.

### Bottlenecks

- Cross-encoder reranking is CPU or accelerator bound.
- Graph extraction calls a chat model once for each chunk during ingestion.
- Semantic chunking embeds every sentence.
- Claim verification calls the chat model once per proposed claim.
- LangGraph agent decisions call the chat model once per decision.
- Ingestion spans Docling parsing and multiple external indexes.

### Availability

Startup currently requires all configured stores to be reachable. There is no degraded-mode startup. This is a simple consistency choice for the current implementation, but future deployments may distinguish required knowledge stores from optional memory stores and expose readiness checks per dependency.

## 15. Testing Strategy

The test suite verifies component behavior under mocked external dependencies, including:

- ingestion and chunk routing;
- BM25, vector, graph, and fused retrieval;
- Agent and Agentic RAG decisions;
- claim verification and abstention;
- memory turn storage and recall;
- store initialization and configuration;
- MCP tool registration and response types.

### Continuous Integration

GitHub Actions runs the automated test suite using `.github/workflows/tests.yml`.

```mermaid
flowchart LR
    Event[Push, pull request, or manual dispatch]
    Runner[GitHub-hosted Ubuntu runner]
    Python[Python 3.11 and uv]
    Install[uv sync --locked --group dev]
    Pytest[uv run --locked pytest]
    Result[Workflow check result]

    Event --> Runner --> Python --> Install --> Pytest --> Result
```

The workflow:

1. Runs on pushes, pull requests, and manual `workflow_dispatch`.
2. Uses a GitHub-hosted Ubuntu runner with Python 3.11.
3. Installs the exact dependency versions recorded in `uv.lock`, including the development test dependencies.
4. Executes the complete pytest suite without changing the locked dependency resolution.
5. Reports success or failure as a workflow check on the triggering commit or pull request.

The job uses only the default read-only repository-content permission and does not require application secrets. The current unit and component tests mock external stores and model providers, so the CI job does not need PostgreSQL, Qdrant, Neo4j, Redis, or model-provider credentials. To make this check a merge requirement, configure the repository's branch protection or ruleset to require the `Python 3.11 tests` check.

The workflow currently tests one Python version. It does not run live-service integration tests, retrieval-quality evaluations, security scans, or load tests. Recommended additions include a service-backed integration job, end-to-end citation provenance tests, tenant-isolation tests, ingestion rollback/reconciliation tests, and load tests for reranking and graph extraction.

## 16. Evolution Roadmap

The following changes should be considered for production readiness:

1. Add authentication, authorization, and tenant-scoped retrieval.
2. Add an asynchronous ingestion queue and idempotent document reprocessing.
3. Add transactional or reconciliation behavior across document stores.
4. Move session and memory operations behind authenticated principal IDs.
5. Add health, readiness, dependency metrics, tracing, and structured logs.
6. Add retry, timeout, circuit-breaker, and fallback policies around model/store calls.
7. Add remote MCP transport controls or restrict it to trusted local environments.
8. Add a retrieval evaluation suite covering recall, reranking quality, graph relevance, and citation support.
9. Add incremental document updates and deletion propagation across all indexes.
10. Persist tool traces and verification outcomes for audit and debugging.