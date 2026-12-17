import tempfile
from pathlib import Path
from uuid import uuid4

import tiktoken
from fastapi import UploadFile
from keystone.ingestion.models import DocumentChunk


class TokenCounter:
    def __init__(self, encoding_name: str = "cl100k_base"):
        self.encoding = tiktoken.get_encoding(encoding_name)

    def count(self, text: str) -> int:
        return len(self.encoding.encode(text))

    def split(
        self,
        text: str,
        max_tokens: int,
        overlap: int = 0
    ) -> list[str]:

        token_ids = self.encoding.encode(text)

        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        if overlap < 0 or overlap >= max_tokens:
            raise ValueError("overlap must be >= 0 and < max_tokens")

        chunks = []
        step = max_tokens - overlap

        for start in range(0, len(token_ids), step):
            token_slice = token_ids[start:start + max_tokens]
            chunks.append(self.encoding.decode(token_slice))

        return chunks


def create_chunk(
    document_id: str,
    content: str,
    index: int,
    strategy: str,
    section: str | None = None,
    page_numbers: list[int] | None = None,
    **metadata
) -> DocumentChunk:

    return DocumentChunk(
        chunk_id=str(uuid4()),
        document_id=document_id,
        content=content,
        chunk_index=index,
        section=section,
        page_numbers=page_numbers or [],
        metadata={
            "strategy": strategy,
            "token_count": TokenCounter().count(content),
            **metadata
        }
    )
    
    
async def save_upload(file: UploadFile) -> str:
    suffix = Path(file.filename or "").suffix
    file_path = None

    try:
        with tempfile.NamedTemporaryFile(
            prefix="agentic-upload-",
            suffix=suffix,
            delete=False,
        ) as temporary_file:
            file_path = temporary_file.name
            while content := await file.read(1024 * 1024):
                temporary_file.write(content)
    except Exception:
        if file_path is not None:
            Path(file_path).unlink(missing_ok=True)
        raise

    if file_path is None:
        raise RuntimeError("Temporary upload file was not created")

    return file_path