# Day 10: Hybrid search and reranking

The retrieval path combines PostgreSQL BM25 (ParadeDB `pg_search`) with Qdrant
dense-vector search, fuses the ranked results with Reciprocal Rank Fusion (RRF),
then reranks the shortlist with a sentence-transformers cross-encoder.

## Storage and ingestion

`PostgresBM25Store` stores each chunk's text and metadata in PostgreSQL and
creates a ParadeDB BM25 index. Initialize its extension, table, and index
before ingesting or searching:

```python
bm25_store = PostgresBM25Store(database_url)
await bm25_store.initialize()
```

Pass `bm25_store` to `Ingester` alongside the Qdrant store:

```python
ingester = Ingester(
    parser=parser,
    chunkers=chunkers,
    embedding_provider=embedding_provider,
    vector_store=qdrant_store,
    bm25_store=bm25_store,
)
```

## Search

Construct a `HybridSearcher` from the connected `QdrantStore` and initialized
`PostgresBM25Store`, then call:

```python
results = await searcher.search(
    "What is the document's retention policy?",
    limit=5,
    candidate_limit=30,
)
```

Each store returns its own ranked list. RRF combines ranks rather than raw
scores, and the cross-encoder reranks the fused shortlist. The default reranker
is `cross-encoder/ms-marco-MiniLM-L6-v2`; it loads on first use. A different
reranker can be injected by implementing `predict(query, documents)`.

Set `POSTGRES_PASSWORD` in the environment before starting the Compose services.