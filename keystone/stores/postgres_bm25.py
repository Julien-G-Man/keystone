from collections.abc import Sequence

import psycopg
from psycopg.types.json import Jsonb
from keystone.ingestion.models import DocumentChunk
from keystone.models import SearchResult


class PostgresBM25Store:
    def __init__(self, dsn: str):
        if not dsn:
            raise ValueError("A PostgreSQL DSN is required")
        self.dsn = dsn

    async def initialize(self) -> None:
        async with await psycopg.AsyncConnection.connect(self.dsn) as connection:
            await connection.execute(
                "CREATE EXTENSION IF NOT EXISTS pg_search CASCADE"
            )
            await connection.execute(
                """
                CREATE TABLE IF NOT EXISTS context_chunks (
                    chunk_id text PRIMARY KEY,
                    document_id text NOT NULL,
                    chunk_index integer NOT NULL,
                    content text NOT NULL,
                    section text,
                    page_numbers integer[] NOT NULL DEFAULT '{}',
                    metadata jsonb NOT NULL DEFAULT '{}'::jsonb
                )
                """
            )
            await connection.execute(
                """
                CREATE INDEX IF NOT EXISTS context_chunks_bm25_idx
                ON context_chunks USING paradedb (chunk_id, content)
                """
            )

    async def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        if not chunks:
            return

        rows = [
            (
                chunk.chunk_id,
                chunk.document_id,
                chunk.chunk_index,
                chunk.content,
                chunk.section,
                chunk.page_numbers,
                Jsonb(chunk.metadata),
            )
            for chunk in chunks
        ]

        async with (
            await psycopg.AsyncConnection.connect(self.dsn) as connection,
            connection.cursor() as cursor,
        ):
            await cursor.executemany(
                """
                INSERT INTO context_chunks (
                    chunk_id, document_id, chunk_index, content,
                    section, page_numbers, metadata
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (chunk_id) DO UPDATE SET
                    document_id = EXCLUDED.document_id,
                    chunk_index = EXCLUDED.chunk_index,
                    content = EXCLUDED.content,
                    section = EXCLUDED.section,
                    page_numbers = EXCLUDED.page_numbers,
                    metadata = EXCLUDED.metadata
                """,
                rows,
            )

    async def search(self, query: str, limit: int = 30) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Search query must not be empty")
        if limit < 1:
            raise ValueError("Search limit must be positive")

        async with (
            await psycopg.AsyncConnection.connect(self.dsn) as connection,
            connection.cursor() as cursor,
        ):
            await cursor.execute(
                """
                SELECT
                    chunk_id, document_id, chunk_index, content,
                    section, page_numbers, metadata,
                    pdb.score(chunk_id) AS score
                FROM context_chunks
                WHERE content ||| %s
                ORDER BY score DESC, chunk_id
                LIMIT %s
                """,
                (query, limit),
            )
            rows = await cursor.fetchall()

        return [
            SearchResult(
                chunk_id=row[0],
                content=row[3],
                score=float(row[7]),
                payload={
                    "document_id": row[1],
                    "chunk_index": row[2],
                    "section": row[4],
                    "page_numbers": row[5],
                    "metadata": row[6],
                },
            )
            for row in rows
        ]