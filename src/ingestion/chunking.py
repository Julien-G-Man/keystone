import re
import numpy as np
from abc import ABC, abstractmethod
from src.embedding import EmbeddingProvider
from src.ingestion.utils import TokenCounter, create_chunk
from src.ingestion.models import DocumentChunk, ParsedDocument


class DocumentChunker(ABC):
    @abstractmethod
    def chunk(self, document: ParsedDocument) -> DocumentChunk:...


class RecursiveChunker:
    def __init__(
        self, 
        max_tokens: int = 500, 
        overlap: int = 50
    ):
        self.max_tokens = max_tokens
        self.overlap = overlap

        self.counter = TokenCounter()

        self.separators = [
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]

    def _split(
        self,
        text: str,
        separator_index: int = 0
    ) -> list[str]:

        if self.counter.count(text) <= self.max_tokens:
            return [text]

        if separator_index >= len(self.separators):
            return self.counter.split(
                text,
                self.max_tokens,
                self.overlap
            )

        separator = self.separators[separator_index]

        if not separator:
            return self.counter.split(
                text,
                self.max_tokens,
                self.overlap
            )

        parts = text.split(separator)

        chunks = []
        current = []

        for part in parts:

            candidate = separator.join(current + [part])

            if (
                current
                and self.counter.count(candidate) > self.max_tokens
            ):

                current_text = separator.join(current)

                chunks.extend(
                    self._split(
                        current_text,
                        separator_index + 1
                    )
                )

                current = [part]

            else:
                current.append(part)

        if current:
            chunks.extend(
                self._split(
                    separator.join(current),
                    separator_index + 1
                )
            )

        return chunks

    def chunk(self, document: ParsedDocument) -> list[DocumentChunk]:

        text_chunks = self._split(document.content)

        return [
            create_chunk(
                document_id=document.document_id,
                content=text,
                index=index,
                strategy="recursive"
            )
            for index, text in enumerate(text_chunks)
            if text.strip()
        ]
        

class SemanticChunker:

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        max_tokens: int = 500,
        similarity_threshold: float = 0.65
    ):

        self.embedding_provider = embedding_provider
        self.max_tokens = max_tokens
        self.similarity_threshold = similarity_threshold

        self.counter = TokenCounter()

    @staticmethod
    def cosine_similarity(a, b):

        a = np.array(a)
        b = np.array(b)

        denominator = np.linalg.norm(a) * np.linalg.norm(b)

        if denominator == 0:
            return 0.0

        return float(np.dot(a, b) / denominator)

    @staticmethod
    def _split_sentences(text: str) -> list[str]:

        sentences = re.split(
            r'(?<=[.!?])\s+',
            text
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    async def chunk(self, document: ParsedDocument) -> list[DocumentChunk]:
        sentences = self._split_sentences(document.content)

        if not sentences:
            return []

        embeddings = await self.embedding_provider.embed_documents(
            sentences
        )

        groups = []
        current_group = [sentences[0]]

        for index in range(1, len(sentences)):

            previous_embedding = embeddings[index - 1]
            current_embedding = embeddings[index]

            similarity = self.cosine_similarity(
                previous_embedding,
                current_embedding
            )

            candidate = " ".join(
                current_group + [sentences[index]]
            )

            exceeds_limit = (
                self.counter.count(candidate) > self.max_tokens
            )

            if (
                similarity < self.similarity_threshold
                or exceeds_limit
            ):

                groups.append(" ".join(current_group))
                current_group = [sentences[index]]

            else:
                current_group.append(sentences[index])

        if current_group:
            groups.append(" ".join(current_group))

        return [
            create_chunk(
                document_id=document.document_id,
                content=text,
                index=index,
                strategy="semantic"
            )
            for index, text in enumerate(groups)
        ]


class StructuralChunker:
    def __init__(self, max_tokens: int = 500):
        self.max_tokens = max_tokens
        self.counter = TokenCounter()

    def _extract_text(self, item, document) -> str:
        label = item.label.value

        if label in {"table", "document_index"}:
            return item.export_to_markdown(doc=document)

        if label in {"picture", "chart"}:
            return item.export_to_markdown(doc=document)
        return getattr(item, "text", "")


    def chunk(self, document: ParsedDocument) -> list[DocumentChunk]:
        if document.raw_document is None:
            raise ValueError("ParsedDocument has no raw DoclingDocument")

        docling_doc = document.raw_document

        chunks = []
        current_content = []
        current_pages = set()
        current_types = set()
        current_section = None

        def flush():
            nonlocal current_content
            nonlocal current_pages
            nonlocal current_types

            if not current_content:
                return

            content = "\n\n".join(current_content)

            chunks.append(
                create_chunk(
                    document_id=document.document_id,
                    content=content,
                    index=len(chunks),
                    strategy="structural",
                    section=current_section,
                    page_numbers=sorted(current_pages),
                    element_types=sorted(current_types)
                )
            )

            current_content = []
            current_pages = set()
            current_types = set()

        for item, level in docling_doc.iterate_items(
            traverse_pictures=True
        ):

            label = item.label.value

            text = self._extract_text(item, docling_doc)

            if not text or not text.strip():
                continue

            # A new section starts a new chunk group.
            if label in {"title", "section_header"}:
                flush()
                current_section = text.strip()

            token_count = self.counter.count(text)

            current_count = self.counter.count(
                "\n\n".join(current_content)
            )

            # Keep document elements together whenever possible.
            if (
                current_content
                and current_count + token_count > self.max_tokens
            ):
                flush()

            current_content.append(text.strip())
            current_types.add(label)

            for provenance in getattr(item, "prov", []):
                current_pages.add(provenance.page_no)

        flush()

        return chunks