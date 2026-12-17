# Keystone

**Evidence-grounded knowledge infrastructure for AI agents.**

Keystone is a document-grounded knowledge system that gives AI agents access to structured, searchable, and verifiable information.

It ingests documents, indexes their contents across lexical, vector, and graph-based storage systems, and exposes retrieval capabilities through an API and an MCP interface. Its answer engine uses bounded tool-calling workflows to retrieve evidence, reason over it, and produce answers with source citations.

The goal is straightforward: help AI agents work with knowledge they can retrieve, trace, and verify rather than relying entirely on information generated from model parameters.

## What Keystone does

Keystone brings together four capabilities:

- **Document ingestion:** Parse documents, preserve their structure, split them into chunks, and index their contents.
- **Hybrid retrieval:** Combine BM25 lexical search and vector similarity using Reciprocal Rank Fusion and cross-encoder reranking.
- **Knowledge graph retrieval:** Extract entities and relationships from documents to support relationship-aware retrieval.
- **Agent orchestration:** Use a bounded LangGraph workflow to select retrieval tools, collect evidence, and generate verified answers.

It also provides a separate memory service for storing recent conversation turns and retrieving longer-term user memories.

## Architecture

```mermaid
flowchart TD
    Client[Client / AI Agent]

    subgraph Interface
        API[FastAPI]
        MCP[MCP Server]
    end

    subgraph Core["Keystone Core"]
        Ingestion[Document Ingestion]
        Retrieval[Hybrid Retrieval]
        Graph[Knowledge Graph Retrieval]
        Agent[Agent Runtime]
        Memory[Memory Service]
    end

    subgraph Storage
        Postgres[(PostgreSQL / ParadeDB)]
        Qdrant[(Qdrant)]
        Neo4j[(Neo4j)]
        Redis[(Redis)]
        PgVector[(pgvector)]
    end

    Client --> API
    Client --> MCP

    API --> Ingestion
    API --> Agent
    API --> Graph
    API --> Memory

    MCP --> Agent

    Ingestion --> Postgres
    Ingestion --> Qdrant
    Ingestion --> Graph
    Graph --> Neo4j

    Agent --> Retrieval
    Agent --> Graph

    Retrieval --> Postgres
    Retrieval --> Qdrant

    Memory --> Redis
    Memory --> PgVector
```

### Retrieval pipeline

Keystone uses multiple retrieval mechanisms rather than relying on a single search strategy.

**Hybrid retrieval**
1. PostgreSQL with ParadeDB performs BM25 lexical search.
2. Qdrant performs vector similarity search.
3. Reciprocal Rank Fusion combines the ranked results.
4. A cross-encoder reranks the candidates.

**Knowledge graph retrieval**

During ingestion, a structured chat model extracts entities and relationships from document chunks. These are stored in Neo4j alongside references to their source chunks.

At query time, Keystone identifies relevant entities and retrieves associated source evidence through graph traversal.

### Agent runtime

The Agent is implemented with LangGraph and exposes two retrieval tools:

- `hybrid_search`
- `knowledge_graph_search`

The runtime follows a bounded tool-calling workflow. It collects evidence from retrieval operations before producing a final response.

An answer finalization stage checks citations against retrieved chunk IDs and reviews claims against their cited source material. Unsupported claims are rejected, and the Agent can abstain when the evidence does not support an answer.

The workflow limits execution to five decisions by default and rejects repeated tool calls with the same tool and query.

## Technology stack

| Component | Technology |
|---|---|
| Language | Python |
| API | FastAPI |
| Agent orchestration | LangGraph, LangChain |
| Document parsing | Docling |
| Embeddings | Sentence Transformers, OpenAI |
| Structured chat | Ollama, OpenAI |
| Lexical search | PostgreSQL, ParadeDB |
| Vector search | Qdrant |
| Knowledge graph | Neo4j |
| Conversation storage | Redis |
| Long-term memory | PostgreSQL, pgvector |
| Model utilities | NumPy, tiktoken |
| MCP integration | Model Context Protocol |

## Getting started

### Requirements

- Python 3.11 or later
- [uv](https://docs.astral.sh/uv/)
- Docker, for running the required data services
- Ollama or an appropriately configured remote model provider

Keystone depends on PostgreSQL with the required extensions, Qdrant, Neo4j, and Redis.

### Installation

Clone the repository:

```powershell
git clone <repository-url>
cd Keystone
```

Install the project dependencies:

```powershell
uv sync
```

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Configure the required model providers and data-store connection settings in `.env`.

The available settings and their defaults are defined in `keystone/settings.py`.

### Running the API

Start the application:

```powershell
uv run python run.py
```

The API runs on:

```text
http://localhost:8000
```

FastAPI's interactive API documentation is available at:

```text
http://localhost:8000/docs
```

**Note:** The required data services and model providers must be running and correctly configured before the application can complete its startup process.

### Running the MCP server

Keystone exposes its Agent through an MCP server using stdio transport.

```powershell
uv run python -m keystone.mcp.server
```

The `answer_question` tool delegates to the existing Agent service. It returns structured answers, citations, tool-call records, and abstention status.

The MCP server uses the same application configuration and data services as the API.

### Running tests

```powershell
uv run pytest
```

## API capabilities

| Endpoint | Description |
|---|---|
| `POST /documents/ingest` | Ingest and index a document |
| `POST /agent/answer` | Run the tool-using Agent |
| `POST /graph/search` | Retrieve evidence through the knowledge graph |
| `POST /memory/turns` | Store a conversation exchange |
| `POST /memory/recall` | Retrieve recent turns and relevant long-term memories |

## Memory

Memory is implemented as a separate service rather than being embedded in the Agent's current reasoning loop.

It provides two forms of storage:

- **Short-term memory:** Redis stores recent conversation turns, scoped by user and session.
- **Long-term memory:** A structured chat model extracts summaries and durable facts, which are embedded and stored in PostgreSQL with pgvector.

The recall service combines recent conversation history with semantically relevant long-term memories.

## Project structure

```text
Keystone/
├── keystone/
│   ├── agent/              # Agent runtime, tools and answer finalization
│   ├── api/                # FastAPI routes and dependencies
│   ├── ingestion/          # Parsing, chunking and ingestion pipeline
│   ├── knowledge_graph/    # Graph indexing and retrieval
│   ├── memory/             # Memory service
│   ├── rag/                # Hybrid retrieval and reranking
│   ├── stores/             # Database and storage implementations
│   ├── mcp/                # MCP server
│   ├── settings.py         # Application configuration
│   └── main.py             # Application composition root
├── tests/
├── scripts/
├── run.py
├── pyproject.toml
├── uv.lock
└── README.md
```

## Current limitations

Keystone's current implementation has several important security boundaries:

- The HTTP API does not yet implement authentication or authorization.
- User and session identifiers are supplied by callers and do not establish identity.
- Document and graph indexes are shared and do not enforce tenant-level isolation.
- Memory, graph retrieval, direct RAG, and Agent orchestration remain separate capabilities.
- Conversation memory is not automatically loaded into the Agent's reasoning workflow.

The MCP interface uses local stdio transport and is intended for trusted local clients. It should not be exposed to untrusted clients without appropriate authentication and retrieval authorization.

These limitations are part of the current implementation and should be addressed before deploying Keystone in environments containing sensitive or tenant-specific data.

## Documentation

Detailed explanations of the ingestion pipeline, retrieval mechanisms, Agent workflow, memory architecture, and application lifecycle belong in the `docs/` directory.

---

**Keystone**  
Evidence-grounded knowledge infrastructure for AI agents.