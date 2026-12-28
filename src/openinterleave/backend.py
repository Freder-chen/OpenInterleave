"""Tokenization and token-level generation on the same vLLM server."""

from collections.abc import AsyncGenerator
from typing import Any, Dict

from openai import AsyncOpenAI


class OpenAICompletionsBackend:
    """Stream token IDs and text from the same vLLM request."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout=120,
    ):
        self.model = model
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key or "EMPTY",
            timeout=timeout,
            max_retries=0,
        )

    async def aclose(self):
        await self.client.close()

    async def tokenize(self, prompt: str | None = None, **options) -> list[int]:
        """Encode text or chat messages without adding another start token."""
        if prompt is not None:
            options["prompt"] = prompt
        # vLLM mounts both tokenizer routes one level above the OpenAI base URL.
        result = await self.client.post(
            "../tokenize",
            body={"model": self.model, "add_special_tokens": False, **options},
            cast_to=Dict[str, Any],
        )
        return result["tokens"]

    async def detokenize(self, token_ids: list[int]) -> str:
        if not token_ids:
            return ""
        result = await self.client.post(
            "../detokenize",
            body={"model": self.model, "tokens": token_ids},
            cast_to=Dict[str, Any],
        )
        return result["prompt"]

    async def generate_tokens(
        self, token_ids: list[int], *, max_tokens: int | None = None, extra_body: dict | None = None
    ) -> AsyncGenerator[tuple[list[int], str, str | None], None]:
        response = await self.client.completions.create(
            model=self.model,
            prompt=token_ids,
            stream=True,
            max_tokens=max_tokens,
            extra_body=dict(
                extra_body or {},
                add_special_tokens=False,
                return_token_ids=True,
                skip_special_tokens=False,
            ),
        )
        async with response:
            async for part in response:
                if not part.choices:
                    continue
                choice = part.choices[0]
                # A final frame can carry only a finish reason.
                ids = getattr(choice, "token_ids", None)
                text = choice.text or ""
                if text and ids is None:
                    raise RuntimeError("Expected vLLM to return token_ids with completion text")
                if ids or text or choice.finish_reason:
                    yield ids or [], text, choice.finish_reason
                if choice.finish_reason:
                    return
        raise RuntimeError("Completion stream ended without a finish reason")
