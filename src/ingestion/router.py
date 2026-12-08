from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile
from src.ingestion.dependencies import get_ingester
from src.ingestion.models import IngestionResult
from src.ingestion.pipeline import Ingester
from src.ingestion.utils import save_upload

router = APIRouter()


@router.post("/documents/ingest", response_model=IngestionResult)
async def ingest_document(
    file: Annotated[UploadFile, File()],
    ingester: Annotated[Ingester, Depends(get_ingester)],
    strategy: str = "structural",
) -> IngestionResult:
    file_path = await save_upload(file)
    try:
        return await ingester.ingest(file_path=file_path, strategy=strategy)
    finally:
        Path(file_path).unlink(missing_ok=True)