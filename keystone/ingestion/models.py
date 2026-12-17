from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParsedDocument:
    document_id: str
    source: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_document: Any = None

@dataclass
class DocumentChunk:
    chunk_id: str
    document_id: str
    content: str

    chunk_index: int
    section: str | None = None

    page_numbers: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class IngestionResult:
    document_id: str
    chunks_created: int
    strategy: str