from src.ingestion.utils import save_upload
from src.ingestion.pipeline import Ingester
from src.ingestion.models import IngestionResult
from fastapi import APIRouter, UploadFile, File, HTTPException

router = APIRouter()

ingester = Ingester()

@router.post("/documents/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    strategy: str = "structural"
):

    # Save uploaded file to temporary/permanent storage.
    file_path = await save_upload(file)

    result = await ingester.ingest(
        file_path=file_path,
        strategy=strategy
    )

    return IngestionResult(
        document_id=result.document_id,
        chunks_created=result.chunks_created,
        strategy=result.strategy
    )