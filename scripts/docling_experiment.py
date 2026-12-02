from pathlib import Path
from dotenv import load_dotenv
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

load_dotenv(Path(__file__).parent.parent.parent / ".env")

ASSETS_DIR = Path(__file__).parent.parent.parent / "assets"
pdf_path = ASSETS_DIR / "momo.pdf"


def inspect_document(file_path: str):
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_formula_enrichment = True
    
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options
            )
        }
    )
    result = converter.convert(file_path)
    markdown = result.document.export_to_markdown()
    
    print("\nDOCUMENT STRUCTURE")
    print("=" * 60)
    print(markdown)
    

if __name__ == "__main__":
    inspect_document(pdf_path)