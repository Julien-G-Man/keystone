
from uuid import uuid4
from pathlib import Path
from dotenv import load_dotenv
from docling.document_converter import DocumentConverter
from keystone.ingestion.models import ParsedDocument

load_dotenv(Path(__file__).parent.parent.parent / ".env")

ASSETS_DIR = Path(__file__).parent.parent.parent / "assets"
pdf_path = ASSETS_DIR / "momo.pdf"
 

class DocumentParser:
    def __init__(self):
        self.converter = DocumentConverter()

    def parse(self, file_path: str) -> ParsedDocument:

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(file_path)

        result = self.converter.convert(str(path))
        document = result.document

        return ParsedDocument(
            document_id=str(uuid4()),
            source=str(path),
            content=document.export_to_markdown(),
            metadata={
                "filename": path.name,
                "extension": path.suffix,
            },
            raw_document=document,
        )