import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from psycopg.conninfo import make_conninfo
from pydantic import BaseModel, ConfigDict, Field, SecretStr


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    postgres_dsn: SecretStr | None = None
    postgres_password: SecretStr | None = None
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, gt=0)
    postgres_database: str = "keystone_db"
    postgres_user: str = "admin"

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "knowledge_base"
    redis_url: str = "redis://localhost:6379/0"
    redis_session_ttl_seconds: int = Field(default=604800, gt=0)
    memory_max_turns: int = Field(default=50, gt=0)
    memory_summary_interval_turns: int = Field(default=5, gt=0)

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr | None = None

    embedding_provider: Literal["huggingface", "openai"] = "huggingface"
    embedding_model: str | None = None
    embedding_dimension: int | None = Field(default=None, gt=0, le=4_000)

    chat_provider: Literal["ollama", "openai"] = "ollama"
    chat_model: str | None = None
    ollama_base_url: str = "http://localhost:11434"

    @classmethod
    def from_environment(cls) -> "Settings":
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")

        postgres_dsn = os.getenv("POSTGRES_DSN")
        postgres_password = os.getenv("POSTGRES_PASSWORD")
        neo4j_password = os.getenv("NEO4J_PASSWORD")
        embedding_model = os.getenv("EMBEDDING_MODEL")
        chat_model = os.getenv("CHAT_MODEL")

        return cls(
            postgres_dsn=(
                SecretStr(postgres_dsn) if postgres_dsn else None
            ),
            postgres_password=(
                SecretStr(postgres_password) if postgres_password else None
            ),
            postgres_host=os.getenv("POSTGRES_HOST", "localhost"),
            postgres_port=int(os.getenv("POSTGRES_PORT", "5432")),
            postgres_database=os.getenv("POSTGRES_DB", "keystone_db"),
            postgres_user=os.getenv("POSTGRES_USER", "admin"),
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "knowledge_base"),
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
            redis_session_ttl_seconds=int(
                os.getenv("REDIS_SESSION_TTL_SECONDS", "604800")
            ),
            memory_max_turns=int(os.getenv("MEMORY_MAX_TURNS", "50")),
            memory_summary_interval_turns=int(
                os.getenv("MEMORY_SUMMARY_INTERVAL_TURNS", "5")
            ),
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=(SecretStr(neo4j_password) if neo4j_password else None),
            embedding_provider=os.getenv(
                "EMBEDDING_PROVIDER",
                "huggingface",
            ).strip().lower(),
            embedding_model=embedding_model.strip() or None if embedding_model else None,
            embedding_dimension=(
                int(os.environ["EMBEDDING_DIMENSION"])
                if os.getenv("EMBEDDING_DIMENSION") is not None
                else None
            ),
            chat_provider=os.getenv("CHAT_PROVIDER", "ollama").strip().lower(),
            chat_model=chat_model.strip() or None if chat_model else None,
            ollama_base_url=os.getenv(
                "OLLAMA_BASE_URL",
                "http://localhost:11434",
            ),
        )

    def postgres_connection_string(self) -> str:
        if self.postgres_dsn is not None:
            return self.postgres_dsn.get_secret_value()
        if self.postgres_password is None:
            raise RuntimeError("Set POSTGRES_DSN or POSTGRES_PASSWORD")

        return make_conninfo(
            host=self.postgres_host,
            port=self.postgres_port,
            dbname=self.postgres_database,
            user=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
        )

    def neo4j_auth_password(self) -> str:
        if self.neo4j_password is None:
            raise RuntimeError("Set NEO4J_PASSWORD")
        return self.neo4j_password.get_secret_value()
