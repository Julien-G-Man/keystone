import os
from typing import Protocol, TypeVar

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel

ModelT = TypeVar("ModelT", bound=BaseModel)


class StructuredChatModel(Protocol):
    async def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ModelT],
    ) -> ModelT:
        """Return a response validated against the requested Pydantic model."""
        ...


class OpenAIStructuredChatModel:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        client: AsyncOpenAI | None = None,
    ):
        if client is None and not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set")
        self.model = model
        self._owns_client = client is None
        self.client = client or AsyncOpenAI()

    async def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ModelT],
    ) -> ModelT:
        response = await self.client.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=response_model,
            temperature=0,
        )
        if not response.choices:
            raise ValueError("The model returned no response choices")

        message = response.choices[0].message
        if message.refusal:
            raise ValueError(
                f"The model refused the structured request: {message.refusal}"
            )
        if message.parsed is None:
            raise ValueError("The model returned no structured response")
        return response_model.model_validate(message.parsed)

    async def close(self) -> None:
        if self._owns_client:
            await self.client.close()


class OllamaStructuredChatModel:
    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        client: httpx.AsyncClient | None = None,
    ):
        self.model = model
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=300,
        )

    async def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ModelT],
    ) -> ModelT:
        response = await self.client.post(
            "/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "format": response_model.model_json_schema(),
                "options": {"temperature": 0},
                "stream": False,
            },
        )
        response.raise_for_status()
        payload = response.json()
        content = payload.get("message", {}).get("content")
        if not isinstance(content, str) or not content:
            raise ValueError("Ollama returned no structured message content")
        return response_model.model_validate_json(content)

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()
