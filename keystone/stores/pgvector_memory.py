import math
from collections.abc import Sequence
from uuid import uuid4

import psycopg
from keystone.models import LongTermMemory


class PgVectorMemoryStore:
    def __init__(self, dsn: str, embedding_dimension: int):
        if not dsn:
            raise ValueError("A PostgreSQL DSN is required")
        if not 1 <= embedding_dimension <= 4_000:
            raise ValueError("embedding_dimension must be between 1 and 4000")
        self.dsn = dsn
        self.embedding_dimension = embedding_dimension
        self.vector_type = "vector" if embedding_dimension <= 2_000 else "halfvec"
        self.vector_operator_class = (
            "vector_cosine_ops"
            if self.vector_type == "vector"
            else "halfvec_cosine_ops"
        )

    async def initialize(self) -> None:
        async with await psycopg.AsyncConnection.connect(self.dsn) as connection:
            await connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS long_term_memories (
                    memory_id uuid PRIMARY KEY,
                    user_id text NOT NULL,
                    session_id text NOT NULL,
                    kind text NOT NULL CHECK (kind IN ('summary', 'fact')),
                    content text NOT NULL,
                    created_at timestamptz NOT NULL DEFAULT now(),
                    embedding {self.vector_type}({self.embedding_dimension})
                    NOT NULL
                )
                """
            )
            await connection.execute(
                """
                CREATE INDEX IF NOT EXISTS long_term_memories_user_session_idx
                ON long_term_memories (user_id, session_id)
                """
            )
            await connection.execute(
                f"""
                CREATE INDEX IF NOT EXISTS long_term_memories_embedding_idx
                ON long_term_memories USING hnsw (
                    embedding {self.vector_operator_class}
                )
                """
            )

    def _serialize_vector(self, vector: Sequence[float]) -> str:
        if len(vector) != self.embedding_dimension:
            raise ValueError(
                "Embedding dimension does not match the memory vector schema"
            )
        values = [float(value) for value in vector]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Embedding values must be finite")
        return "[" + ",".join(repr(value) for value in values) + "]"

    async def replace_session_memories(
        self,
        user_id: str,
        session_id: str,
        records: Sequence[tuple[str, str, Sequence[float]]],
    ) -> None:
        rows = [
            (
                str(uuid4()),
                user_id,
                session_id,
                kind,
                content,
                self._serialize_vector(vector),
            )
            for kind, content, vector in records
            if content.strip()
        ]
        if not rows:
            return

        async with await psycopg.AsyncConnection.connect(self.dsn) as connection:
            await connection.execute(
                """
                DELETE FROM long_term_memories
                WHERE user_id = %s AND session_id = %s
                """,
                (user_id, session_id),
            )
            async with connection.cursor() as cursor:
                await cursor.executemany(
                    f"""
                    INSERT INTO long_term_memories (
                        memory_id, user_id, session_id, kind, content, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s::{self.vector_type})
                    """,
                    rows,
                )

    async def get_session_memories(
        self,
        user_id: str,
        session_id: str,
    ) -> list[LongTermMemory]:
        async with (
            await psycopg.AsyncConnection.connect(self.dsn) as connection,
            connection.cursor() as cursor,
        ):
            await cursor.execute(
                """
                SELECT memory_id, kind, session_id, content, created_at
                FROM long_term_memories
                WHERE user_id = %s AND session_id = %s
                ORDER BY created_at, memory_id
                """,
                (user_id, session_id),
            )
            rows = await cursor.fetchall()
        return [
            LongTermMemory(
                memory_id=str(row[0]),
                kind=row[1],
                session_id=row[2],
                content=row[3],
                created_at=row[4],
            )
            for row in rows
        ]

    async def search(
        self,
        user_id: str,
        query_vector: Sequence[float],
        limit: int = 5,
    ) -> list[LongTermMemory]:
        if limit < 1:
            raise ValueError("limit must be positive")
        serialized_vector = self._serialize_vector(query_vector)
        async with (
            await psycopg.AsyncConnection.connect(self.dsn) as connection,
            connection.cursor() as cursor,
        ):
            await cursor.execute(
                f"""
                SELECT
                    memory_id, kind, session_id, content, created_at,
                    1 - (embedding <=> %s::{self.vector_type}) AS similarity
                FROM long_term_memories
                WHERE user_id = %s
                ORDER BY embedding <=> %s::{self.vector_type}, memory_id
                LIMIT %s
                """,
                (
                    serialized_vector,
                    user_id,
                    serialized_vector,
                    limit,
                ),
            )
            rows = await cursor.fetchall()
        return [
            LongTermMemory(
                memory_id=str(row[0]),
                kind=row[1],
                session_id=row[2],
                content=row[3],
                created_at=row[4],
                similarity=float(row[5]),
            )
            for row in rows
        ]
