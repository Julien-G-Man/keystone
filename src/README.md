# Enterprise Knowledge Agent

The Enterprise Knowledge Agent is a document-grounded answering service. It
ingests documents into lexical, vector, and graph indexes; retrieves source
evidence through hybrid search or graph search; and uses a bounded,
tool-using Agent to produce verified answers. Conversation memory is available
as a separate capability.

This document describes the architecture that is implemented in this source
tree.

## System architecture

```mermaid
flowchart LR
    Client --> API[FastAPI routers]

    API --> Ingest[Ingester]
    API --> Agent[Agent]
    API --> Graph[GraphRetriever]
    API --> Memory[MemoryService]

    Ingest --> Parse[Parser and chunkers]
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

The service is divided into four main concerns:

1. **Ingestion** converts files into indexed source chunks.
2. **Retrieval** finds evidence through hybrid lexical/vector search or
   knowledge-graph search.
3. **Answer orchestration** selects retrieval capabilities, reasons over
   returned evidence, and verifies cited claims.
4. **Memory** stores recent conversation turns and separately extracts and
   retrieves longer-term memories.

## Application lifecycle and dependency wiring

[`main.py`](main.py) is the composition root. `create_app` reads
[`settings.py`](settings.py), selects embedding and structured chat providers,
constructs the storage clients and application services, initializes the
stores, and attaches the services to `app.state`. API routes retrieve the
configured service through FastAPI dependencies rather than constructing their
own clients.

The FastAPI lifespan owns connections and closes them on shutdown. Startup
connects to Qdrant, initializes the PostgreSQL BM25 and pgvector schemas,
checks Redis, and connects to and initializes Neo4j.

The default model providers are local Hugging Face embeddings and Ollama
structured chat. OpenAI implementations can be selected by configuration.
Hybrid retrieval uses a sentence-transformers cross-encoder by default; it
loads on first use. Provider clients are injected into services so workflow
logic does not own provider-specific connection setup.

## Document ingestion

`POST /documents/ingest` accepts a file and an optional chunking strategy. The
route stores the upload temporarily and removes it when ingestion completes.
[`Ingester`](ingestion/pipeline.py) coordinates the following pipeline:

1. [`DocumentParser`](ingestion/parsing.py) converts the file with Docling and
   returns parsed content, metadata, and the underlying document structure.
2. A chunker creates `DocumentChunk` records. The available strategies are
   `structural`, `recursive`, and `semantic`.
3. The embedding provider creates one vector for each chunk.
4. The ingester writes text and metadata to PostgreSQL/ParadeDB and vectors
   with payloads to Qdrant.
5. The configured [`KnowledgeGraphIndexer`](knowledge_graph/indexer.py) asks
   the structured chat model to extract entities and relationships from each
   chunk, then stores the graph and source chunk in Neo4j.

Chunk IDs are shared across the indexes. Retrieval can therefore return a
stable ID and source text/metadata for citations, regardless of which index
found the chunk. The graph indexer is optional in the ingestion service, but
the application currently configures it.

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

    C->>API: Upload file and strategy
    API->>I: Ingest temporary file
    I->>P: Parse and split into chunks
    P-->>I: Parsed document and chunks
    I->>E: Embed chunk content
    E-->>I: Chunk vectors
    I->>Q: Store vectors and payloads
    I->>B: Store searchable text and metadata
    loop For each chunk
        I->>K: Index source chunk
        K->>M: Extract entities and relationships
        M-->>K: Structured graph facts
        K->>N: Store facts and source evidence
    end
    API-->>C: Ingestion result
```

## Retrieval architecture

### Hybrid lexical and vector search

[`HybridSearcher`](rag/retrieval.py) runs two searches in parallel:

- PostgreSQL with ParadeDB `pg_search` returns BM25-ranked text chunks.
- Qdrant returns vector-similarity-ranked chunks.

The searcher converts the hits to a shared `SearchResult` shape, merges the
ranked lists using Reciprocal Rank Fusion (RRF), and sends the fused candidate
set to a cross-encoder reranker. The highest-ranked results up to the requested
limit are returned. This separates store-specific ranking from orchestration:
the searcher owns fusion and reranking; the caller decides when to use hybrid
search.

### Knowledge graph retrieval

[`KnowledgeGraphIndexer`](knowledge_graph/indexer.py) extracts graph facts
during ingestion. [`Neo4jGraphStore`](stores/neo4j_graph.py) stores entities,
relationships, and source chunks. Relationships retain their source chunk ID
so graph retrieval can return evidence, not just graph nodes.

[`GraphRetriever`](knowledge_graph/retrieval.py) asks the structured chat
model to identify entities in a question, then queries Neo4j for chunks that
mention those entities and chunks supporting directly related relationships.
Graph results remain a separate capability; they are not merged into the
hybrid RRF ranking.

## Answer orchestration

### Agent answer workflow: `POST /agent/answer`

[`Agent`](agent/agent.py) is the public Agent service. It creates actual
decorated `@tool` functions from [`agent/tools.py`](agent/tools.py) and
compiles the LangGraph workflow in [`agent/runtime.py`](agent/runtime.py).
The tools are:

- `hybrid_search`, which invokes the BM25/vector/RRF/reranking pipeline.
- `knowledge_graph_search`, which invokes graph retrieval.

The Agent model emits a structured `AgentDecision`: either a tool name and
query, or final claims with cited chunk IDs. The runtime translates tool
decisions into LangChain tool calls, and LangGraph's `ToolNode` executes the
decorated tools.

```mermaid
flowchart TD
    Start([Start]) --> Decide[Agent node: structured decision]
    Decide -->|tool_call| Tools[ToolNode dispatches decorated tool]
    Tools --> Observe[Validate results and collect evidence]
    Observe --> Limit{Iteration limit reached?}
    Limit -->|No| Decide
    Limit -->|Yes| Error[Raise iteration-limit error]
    Decide -->|final| Verify[Verify claims and build citations]
    Verify --> End([AgentResponse])
```

[`AgentState`](agent/state.py) holds the question, prior observations,
evidence keyed by chunk ID, tool-call records, attempted calls, decision
count, and response. After each tool call, the graph validates its returned
results, adds source evidence, records the observation, and loops back to the
Agent node. The following model decision sees the question and accumulated
steps.

The loop rejects repeated calls using the same tool and case-insensitive query
and is bounded to five decisions by default. If it reaches the limit before a
final decision, it raises an error instead of returning a fabricated answer.

[`AnswerFinalizer`](agent/finalize.py) rejects citations to unknown chunk IDs
and asks the model to review each claim against only the cited source chunks.
Only supported claims are retained. Citation excerpts and metadata are built
from retrieved chunks; if none of the claims are supported, the Agent abstains.
Agent state is per invocation, and the Agent does not currently load
conversation memory.

## Conversation memory

Memory is a separate capability exposed by `POST /memory/turns` and
`POST /memory/recall`; the Agent does not invoke it automatically.

[`MemoryService`](memory/service.py) stores recent turns in
[`RedisSessionStore`](stores/redis_sessions.py). At a configurable interval,
it sends recent turns and existing session memories to the structured chat
model to produce a summary and durable facts. The service embeds those records
and writes them to [`PgVectorMemoryStore`](stores/pgvector_memory.py).

Recall returns recent turns from Redis and performs a semantic search over
long-term memories in pgvector. Recent turns are scoped by user and session;
long-term recall is scoped by user and may include memories from that user's
other sessions.

## HTTP API

| Endpoint | Responsibility |
| --- | --- |
| `POST /documents/ingest` | Parse, chunk, and index an uploaded document |
| `POST /agent/answer` | Run the LangGraph tool-using Agent |
| `POST /graph/search` | Extract question entities and retrieve graph evidence |
| `POST /memory/turns` | Store an exchange and periodically update long-term memory |
| `POST /memory/recall` | Return recent turns and relevant long-term memories |

Routers and dependency wiring live in [`api/`](api/). Shared request and
response contracts live in [`models.py`](models.py), and prompts and prompt
builders live in [`prompts.py`](prompts.py). Routers return `503 Service
Unavailable` when a required service is not configured.

## MCP interface

[`mcp/server.py`](mcp/server.py) exposes the Agent to local MCP-compatible
hosts over stdio. Its `answer_question` tool delegates to the existing
`Agent.answer` service and returns the structured answer, citations, tool
calls, and abstention status. It does not duplicate Agent orchestration or
expose the underlying stores.

Run it from the `02-context-engineering` directory:

```powershell
uv run python -m src.mcp.server
```

The MCP server starts the same application lifespan as the API, so the model
and data-store configuration and services must be available. The process uses
stdio and prints no protocol output to stdout. This local transport is intended
for trusted local clients only: the API and indexes do not yet enforce user
identity or per-user document access. Do not expose this MCP server over HTTP
until authentication and retrieval authorization are implemented.

## Persistence and local dependencies

| Service | Responsibility |
| --- | --- |
| PostgreSQL with ParadeDB `pg_search` | Lexical index of document chunks |
| Qdrant | Dense vectors and chunk payloads |
| Neo4j | Extracted entities, relationships, and source chunk evidence |
| Redis | Bounded recent conversation turns and session counts |
| PostgreSQL with pgvector | Long-term memory embeddings |

The local data services are defined in [`compose.yml`](../../compose.yml).
Configuration is loaded by [`Settings`](settings.py) from environment
variables and the repository `.env` file. Chat and embedding providers can be
local or remote; when remote providers are selected, the corresponding input
text and prompts are sent to those providers.

## Current trust and product boundaries

- The API currently has no HTTP authentication or authorization layer.
- Memory routes accept caller-supplied `user_id` and `session_id`; those
  values do not prove identity or ownership.
- Document and graph indexes are shared and are not filtered by tenant or
  owner.
- The Agent, direct RAG workflow, graph search, and memory are separate
  services; memory is not part of the Agent's current ReAct loop.

These are current implementation boundaries, not claims of production-grade
access control or tenant isolation.
