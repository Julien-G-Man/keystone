from pydantic import BaseModel

class EmbeddingResponse(BaseModel):
    text: str