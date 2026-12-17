from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from keystone.ingestion.models import IngestionResult
from keystone.api.ingestion import router


def test_upload_route_injects_ingester_and_cleans_temporary_upload():
    class FakeIngester:
        async def ingest(self, file_path, strategy):
            self.file_path = Path(file_path)
            self.strategy = strategy
            assert self.file_path.read_bytes() == b"test document"
            return IngestionResult(
                document_id="document-1",
                chunks_created=1,
                strategy=strategy,
            )

    app = FastAPI()
    ingester = FakeIngester()
    app.state.ingester = ingester
    app.include_router(router)

    with TestClient(app) as client:
        response = client.post(
            "/documents/ingest",
            files={"file": ("document.txt", b"test document", "text/plain")},
            data={"strategy": "structural"},
        )

    assert response.status_code == 200
    assert response.json() == {
        "document_id": "document-1",
        "chunks_created": 1,
        "strategy": "structural",
    }
    assert ingester.strategy == "structural"
    assert not ingester.file_path.exists()
