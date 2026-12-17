import pytest
from psycopg.conninfo import conninfo_to_dict
from pydantic import SecretStr, ValidationError

from keystone.settings import Settings


def test_settings_load_environment_values(monkeypatch):
    monkeypatch.setenv("POSTGRES_DSN", "postgresql://db.example/agentic")
    monkeypatch.setenv("EMBEDDING_PROVIDER", " OPENAI ")
    monkeypatch.setenv("EMBEDDING_DIMENSION", "1024")
    monkeypatch.setenv("CHAT_PROVIDER", " OLLAMA ")
    monkeypatch.setenv("QDRANT_COLLECTION", "test-knowledge")
    monkeypatch.setenv("REDIS_SESSION_TTL_SECONDS", "123")
    monkeypatch.setenv("MEMORY_SUMMARY_INTERVAL_TURNS", "2")
    monkeypatch.setenv("NEO4J_URI", "bolt://graph.example:7687")
    monkeypatch.setenv("NEO4J_USER", "graph-user")
    monkeypatch.setenv("NEO4J_PASSWORD", "graph-password")

    settings = Settings.from_environment()

    assert settings.postgres_connection_string() == "postgresql://db.example/agentic"
    assert settings.embedding_provider == "openai"
    assert settings.embedding_dimension == 1024
    assert settings.chat_provider == "ollama"
    assert settings.qdrant_collection == "test-knowledge"
    assert settings.redis_session_ttl_seconds == 123
    assert settings.memory_summary_interval_turns == 2
    assert settings.neo4j_uri == "bolt://graph.example:7687"
    assert settings.neo4j_user == "graph-user"
    assert settings.neo4j_auth_password() == "graph-password"


def test_settings_build_postgres_connection_string_from_password():
    settings = Settings(
        postgres_password=SecretStr("p@ss word"),
        postgres_host="postgres",
    )

    connection_details = conninfo_to_dict(settings.postgres_connection_string())

    assert connection_details["host"] == "postgres"
    assert connection_details["dbname"] == "keystone_db"
    assert connection_details["password"] == "p@ss word"


def test_settings_reject_invalid_embedding_dimension():
    with pytest.raises(ValidationError):
        Settings(embedding_dimension=0)
    with pytest.raises(ValidationError):
        Settings(embedding_dimension=4_001)
