import hashlib

from redis.asyncio import Redis
from keystone.models import ConversationTurn


class RedisSessionStore:
    def __init__(
        self,
        client: Redis,
        *,
        ttl_seconds: int = 604800,
        max_turns: int = 50,
    ):
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be positive")
        if max_turns < 1:
            raise ValueError("max_turns must be positive")
        self.client = client
        self.ttl_seconds = ttl_seconds
        self.max_turns = max_turns

    @staticmethod
    def _key(user_id: str, session_id: str, suffix: str) -> str:
        identity = f"{len(user_id)}:{user_id}{session_id}".encode()
        digest = hashlib.sha256(identity).hexdigest()
        return f"context:memory:{digest}:{suffix}"

    async def append_turns(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> int:
        turns_key = self._key(user_id, session_id, "turns")
        count_key = self._key(user_id, session_id, "count")
        values = [
            ConversationTurn(role="user", content=user_message).model_dump_json(),
            ConversationTurn(
                role="assistant",
                content=assistant_message,
            ).model_dump_json(),
        ]
        async with self.client.pipeline(transaction=True) as pipeline:
            pipeline.rpush(turns_key, *values)
            pipeline.ltrim(turns_key, -self.max_turns * 2, -1)
            pipeline.expire(turns_key, self.ttl_seconds)
            pipeline.incr(count_key)
            pipeline.expire(count_key, self.ttl_seconds)
            result = await pipeline.execute()
        return int(result[3])

    async def get_turns(
        self,
        user_id: str,
        session_id: str,
    ) -> list[ConversationTurn]:
        values = await self.client.lrange(
            self._key(user_id, session_id, "turns"),
            0,
            -1,
        )
        return [
            ConversationTurn.model_validate_json(value)
            for value in values
        ]

    async def close(self) -> None:
        await self.client.aclose()
