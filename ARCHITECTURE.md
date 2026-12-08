# Context Engineering: System Architecture

This document describes the running system in `02-context-engineering`: its
application composition, ingestion and retrieval paths, the Agent's
LangGraph orchestration, and the separate memory capability. It reflects the
current implementation; it is not a proposed target architecture.

## Architectural overview

The application is a FastAPI service composed at startup. Thin API routers
validate requests and resolve services from `app.state`; application services
coordinate model calls and storage adapters. The stores remain separate because
they support different retrieval and persistence needs.

```mermaid
flowchart LR
    Client --> API[FastAPI routers]

    API --> Ingest[Ingester]
    API --> Agent[Agent]
    API --> RAG[AgenticRAG]
    API --> Graph[GraphRetriever]
    API --> Memory[MemoryService]

    Ingest --> Parse[DocumentParser and chunkers]
    Parse --> Embed[Embedding provider]
    Embed --> Qdrant[(Qdrant vectors)]
    Ingest --> BM25[(PostgreSQL / ParadeDB BM25)]
    Ingest --> GraphIndex[KnowledgeGraphIndexer]
    GraphIndex --> Chat[Structured chat model]
    GraphIndex --> Neo4j[(Neo4j graph)]

    Agent --> Chat
    Agent --> HybridTool[hybrid_search tool]
    Agent --> GraphTool[knowledge_graph_search tool]
    HybridTool --> Hybrid[HybridSearcher]
    RAG --> Hybrid
    Hybrid --> Qdrant
    Hybrid --> BM25
    Hybrid --> Reranker[Cross-encoder reranker]
    GraphTool --> Graph
    Graph --> Chat
    Graph --> Neo4j

    Memory --> Chat
    Memory --> Embed
    Memory --> Redis[(Redis session turns)]
    Memory --> PgVector[(PostgreSQL / pgvector memories)]
```

### Main code boundaries

| Responsibility | Implementation |
| --- | --- |
| Application composition and resource lifecycle | [`src/main.py`](src/main.py) |
| HTTP routes | [`src/api/`](src/api/) |
| Agent service and LangGraph workflow | [`src/agent/`](src/agent/) |
| Direct iterative RAG workflow | [`src/rag/agentic_rag.py`](src/rag/agentic_rag.py) |
| Hybrid retrieval and reranking | [`src/rag/retrieval.py`](src/rag/retrieval.py) |
| Document ingestion | [`src/ingestion/`](src/ingestion/) |
| Knowledge-graph indexing and retrieval | [`src/knowledge_graph/`](src/knowledge_graph/) |
| Conversation and long-term memory | [`src/memory/service.py`](src/memory/service.py) |
| External storage adapters | [`src/stores/`](src/stores/) |
| Shared API and model contracts | [`src/models.py`](src/models.py) |
| Prompt text and prompt builders | [`src/prompts.py`](src/prompts.py) |
| Environment-backed configuration | [`src/settings.py`](src/settings.py) |

## Application composition and lifecycle

[`create_app`](src/main.py) is the composition root. It loads a validated
[`Settings`](src/settings.py) instance, selects an embedding provider and a
structured chat model, creates the storage clients, initializes the stores,
and constructs the services. The services are attached to `app.state`; route
dependencies retrieve them when requests arrive.

At startup the application connects to Qdrant, initializes the ParadeDB BM25
table and index, initializes the pgvector memory table and index, checks Redis,
and connects to and initializes Neo4j. The FastAPI lifespan uses an
`AsyncExitStack` to close clients when the application shuts down. Routes do
not construct their own clients.

The default providers are local Hugging Face embeddings and Ollama structured
chat. Settings can select OpenAI for either capability. The hybrid searcher
also uses a sentence-transformers cross-encoder by default; it loads when
reranking is first needed. Provider selection and connection settings are
configured through environment variables and `.env`; see
[`src/settings.py`](src/settings.py) and the project
[`README.md`](README.md).

## Document ingestion and indexing

`POST /documents/ingest` accepts an upload and an optional chunking strategy.
The route writes the upload to a temporary file, invokes the configured
[`Ingester`](src/ingestion/pipeline.py), and removes the temporary file when
ingestion finishes.

The ingestion sequence is:

1. [`DocumentParser`](src/ingestion/parsing.py) converts the file with
   Docling and returns the parsed content and document metadata.
2. The selected chunker creates `DocumentChunk` records. The supported
   strategies are `structural`, `recursive`, and `semantic`; structural
   chunking preserves document structure and page information where available.
3. The embedding provider creates vectors for the chunks.
4. The ingester writes chunk text and metadata to PostgreSQL/ParadeDB and
   vectors plus payloads to Qdrant.
5. The configured [`KnowledgeGraphIndexer`](src/knowledge_graph/indexer.py)
   asks the structured chat model to extract entities and relationships from
   each chunk, then asks Neo4j to persist them.

Each chunk has a `chunk_id` shared by the search indexes and graph evidence.
That ID lets retrieval results be joined to source text and metadata for
citations. The graph indexer is optional in `Ingester`, though the application
composition currently configures it.

```mermaid
sequenceDiagram
    participant C as Client
    participant API as Ingestion route
    participant I as Ingester
    participant P as Parser and chunker
    participant E as Embedding provider
    participant Q as Qdrant
    participant B as PostgreSQL BM25
    participant K as Graph indexer
    participant M as Chat model
    participant N as Neo4j

    C->>API: Upload document and strategy
    API->>I: ingest temporary file
    I->>P: Parse document and create chunks
    P-->>I: Document and chunks
    I->>E: Embed chunk text
    E-->>I: Chunk vectors
    I->>Q: Store vectors and chunk payloads
    I->>B: Upsert text and metadata
    loop Each chunk
        I->>K: Index chunk
        K->>M: Extract entities and relationships
        M-->>K: Structured graph extraction
        K->>N: Upsert chunk, entities, and relations
    end
    API-->>C: Ingestion result
```

## Retrieval capabilities

### Hybrid search

[`HybridSearcher`](src/rag/retrieval.py) combines lexical and semantic
retrieval. It runs the PostgreSQL BM25 search and Qdrant vector search in
parallel, converts vector hits to the shared `SearchResult` shape, and fuses
the ranked lists with Reciprocal Rank Fusion (RRF). A cross-encoder scores the
fused candidates, and the highest-scoring results up to the requested limit
are returned.

The two source indexes are intentionally separate:

| Store | Data and responsibility |
| --- | --- |
| PostgreSQL with ParadeDB `pg_search` | Chunk text and metadata for BM25 search |
| Qdrant | Chunk embeddings and payloads for dense-vector search |

The searcher consumes store interfaces, while the Agent receives the concrete
`HybridSearcher` service. Search fusion and reranking are retrieval
responsibilities; the Agent decides whether and when to invoke that capability.

### Knowledge-graph retrieval

[`KnowledgeGraphIndexer`](src/knowledge_graph/indexer.py) extracts graph facts
from source chunks during ingestion. [`Neo4jGraphStore`](src/stores/neo4j_graph.py)
stores entities, relationships, and source `DocumentChunk` nodes. Relationships
retain their source chunk ID so graph results can return evidence rather than
only entity names.

[`GraphRetriever`](src/knowledge_graph/retrieval.py) uses the structured chat
model to extract entity names from a question, then asks Neo4j for chunks that
mention those entities and chunks supporting a directly related relationship.
It returns those source chunks as `SearchResult` values. Graph retrieval is a
separate capability from hybrid search; it is not silently folded into RRF.

## Answer orchestration

The application currently exposes two distinct answer workflows. They share
the hybrid search service, but they do not share an orchestration loop.

### Tool-using Agent: `POST /agent/answer`

[`Agent`](src/agent/agent.py) is the service entry point. It builds the
decorated tools from [`src/agent/tools.py`](src/agent/tools.py), compiles the
LangGraph workflow defined in [`src/agent/runtime.py`](src/agent/runtime.py),
and invokes it for each question. The current tool set is:

- `hybrid_search`: BM25 plus vector retrieval, RRF, and reranking.
- `knowledge_graph_search`: entity-based graph retrieval returning source
  chunks.

The model returns a structured `AgentDecision`: either a tool name and query,
or final claims with cited chunk IDs. LangGraph's `ToolNode` dispatches the
actual decorated tool functions; there is no separate search-tool wrapper
class.

```mermaid
flowchart TD
    Start([Start]) --> Decide[Agent node: structured decision]
    Decide -->|tool_call| Tools[ToolNode dispatches @tool]
    Tools --> Observe[Collect and validate SearchResult observations]
    Observe --> Guard{Iteration limit reached?}
    Guard -->|No| Decide
    Guard -->|Yes| Limit[Raise iteration-limit error]
    Decide -->|final| Finalize[Verify claims and build citations]
    Finalize --> End([End with AgentResponse])
```

The graph state in [`src/agent/state.py`](src/agent/state.py) holds the
question, prior tool observations, evidence keyed by chunk ID, tool-call
records, attempted calls, decision count, and final response. After each tool
call, the observation node validates the JSON result, adds the source chunks to
the evidence map, records the query and observations, and returns control to
the Agent node. The next decision prompt contains the original question and
the accumulated steps.

The loop rejects a repeated call with the same tool and case-insensitive query.
It is bounded by `max_iterations` (five by default). If the limit is reached
after a tool call, before the model produces a final decision, the invocation
raises an iteration-limit error rather than synthesizing an answer.

[`AnswerFinalizer`](src/agent/finalize.py) checks that every cited chunk ID is
present in the collected evidence. It asks the structured chat model to review
each claim against only its cited source text, retains supported claims, and
builds citation excerpts and metadata from the retrieved chunks. If no claim
is supported, the response abstains.

Agent state exists for a single invocation. The Agent does not currently
recall or inject the separate memory service's conversation history.

### Iterative RAG: `POST /answer`

[`AgenticRAG`](src/rag/agentic_rag.py) remains a separate, direct RAG workflow.
It searches with `HybridSearcher`, asks a relevance model whether results are
sufficient, and may perform bounded follow-up searches using rewritten
queries. If evidence is sufficient, it drafts claims and verifies each claim
against cited passages. It returns an abstention when evidence is insufficient
or no claims pass verification.

Unlike the tool-using Agent, this workflow does not select among decorated
tools and does not use graph retrieval. Keeping both endpoints means the
application currently has two top-level answer orchestrators; callers choose
between them by endpoint.

## Memory subsystem

Memory is an independent capability exposed by `POST /memory/turns` and
`POST /memory/recall`; it is not automatically invoked by either answer
orchestrator.

[`MemoryService`](src/memory/service.py) writes each user/assistant exchange
to [`RedisSessionStore`](src/stores/redis_sessions.py). Redis keeps a bounded
recent turn list and a session turn count, with a configurable TTL. At each
summary interval, the service sends the latest interval of turns and existing
memories for that session to the structured chat model. The resulting summary
and facts are embedded and stored in
[`PgVectorMemoryStore`](src/stores/pgvector_memory.py).

Recall obtains recent turns from Redis and embeds the query for a pgvector
similarity search. Recent turns are session-scoped; semantic long-term search
is scoped by `user_id`, so it can return memories from that user's sessions.
The request supplies both IDs, but the current API has no authentication layer
that establishes their ownership. In a production deployment, derive identity
from authenticated credentials rather than trusting caller-supplied IDs.

## HTTP surface

| Endpoint | Service | Purpose |
| --- | --- | --- |
| `POST /documents/ingest` | `Ingester` | Parse, chunk, and index an uploaded document |
| `POST /answer` | `AgenticRAG` | Run bounded iterative hybrid RAG |
| `POST /agent/answer` | `Agent` | Run tool-using LangGraph orchestration |
| `POST /graph/search` | `GraphRetriever` | Extract question entities and retrieve graph evidence |
| `POST /memory/turns` | `MemoryService` | Store a turn and periodically update long-term memory |
| `POST /memory/recall` | `MemoryService` | Return recent turns and semantically relevant memories |

The routes and request/response models are defined in [`src/api/`](src/api/)
and [`src/models.py`](src/models.py). Routers use FastAPI dependencies to
resolve services from application state and return `503` if a service is not
configured.

## Persistence and external services

[`compose.yml`](../compose.yml) provides the local data services:

| Service | Role |
| --- | --- |
| ParadeDB PostgreSQL | BM25 chunk index and pgvector long-term memories |
| Qdrant | Dense vectors for document chunks |
| Neo4j | Extracted entities, relationships, and source chunk evidence |
| Redis | Bounded recent conversation turns and session counts |

The configured embedding provider is shared by ingestion, Qdrant query
embedding, semantic chunking, and memory. The structured chat model is shared
by Agent decisions and claim review, AgenticRAG judgments and verification,
graph extraction and entity selection, and memory extraction. These are
provider dependencies injected at composition time; the domain services do not
create their own model clients.

## Important current boundaries

- Hybrid retrieval, graph retrieval, and memory are separate services with
  separate endpoints and storage responsibilities.
- The Agent can choose hybrid or graph search as tools, but cannot currently
  call memory tools.
- `/answer` and `/agent/answer` are distinct implementations and can produce
  different orchestration traces and response details.
- The API accepts memory identity values from the caller and currently has no
  authentication or authorization layer.
- Model and embedding provider selection is configurable, but selecting a
  remote provider means the corresponding prompts or input text are sent to
  that provider.