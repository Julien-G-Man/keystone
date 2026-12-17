from fastapi import HTTPException, Request, status
from keystone.ingestion.pipeline import Ingester


def get_ingester(request: Request) -> Ingester:
    ingester = getattr(request.app.state, "ingester", None)
    if ingester is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document ingestion is not configured",
        )
    return ingester
