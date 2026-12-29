"""Tokenization and token-level generation on vLLM 0.32.0 or later."""

from collections.abc import AsyncGenerator
from typing import Any

from openai import AsyncOpenAI
from typing_extensions import Self


class VLLMBackend:
    """Stream token IDs and text from the same vLLM request."""

    max_model_len: int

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

    async def __aenter__(self) -> Self:
        try:
            models = await self.client.models.list()
            model = next((m for m in models.data if m.id == self.model), None)
            limit = getattr(model, "max_model_len", None)
            if type(limit) is not int or limit <= 0:
                raise ValueError(f"/v1/models did not report max_model_len for {self.model!r}")
            self.max_model_len = limit
            return self
        except BaseException:
            await self.client.close()
            raise

    async def __aexit__(self, *exc) -> None:
        await self.client.close()

    async def tokenize(self, prompt: str) -> list[int]:
        """Encode text rendered by the model protocol."""
        # vLLM mounts both tokenizer routes one level above the OpenAI base URL.
        result = await self.client.post(
            "../tokenize",
            body={"model": self.model, "prompt": prompt, "add_special_tokens": False},
            cast_to=dict[str, Any],
        )
        return result["tokens"]

    async def detokenize(self, token_ids: list[int]) -> str:
        if not token_ids:
            return ""
        result = await self.client.post(
            "../detokenize",
            body={"model": self.model, "tokens": token_ids},
            cast_to=dict[str, Any],
        )
        return result["prompt"]

    async def generate_tokens(
        self, token_ids: list[int], *, extra_body: dict | None = None
    ) -> AsyncGenerator[tuple[list[int], str, str | None], None]:
        """Stream one completion. vLLM limits output to the remaining context."""
        response = await self.client.completions.create(
            model=self.model,
            prompt=token_ids,
            stream=True,
            extra_body=dict(
                extra_body or {},
                n=1,
                max_tokens=self.max_model_len,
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
