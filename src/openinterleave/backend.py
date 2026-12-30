"""Tokenization and token-level generation on vLLM 0.32.0 or later."""

from collections.abc import AsyncGenerator, Sequence
from typing import Any

from openai import AsyncOpenAI, AsyncStream, BadRequestError
from typing_extensions import Self

from .context import ContextError


class VLLMBackend:
    """Stream token IDs and text from a vLLM server. Pass its root URL as base_url."""

    max_model_len: int

    def __init__(self, *, base_url: str, model: str, api_key: str | None = None):
        self.model = model
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key or "EMPTY", max_retries=0)

    async def __aenter__(self) -> Self:
        try:
            models = await self.client.get("/v1/models", cast_to=dict[str, Any])
            for model in models["data"]:
                limit = model.get("max_model_len")
                if model["id"] == self.model and type(limit) is int and limit > 0:
                    self.max_model_len = limit
                    return self
            raise ValueError(f"/v1/models did not report max_model_len for {self.model!r}")
        except BaseException:
            await self.client.close()
            raise

    async def __aexit__(self, *exc) -> None:
        await self.client.close()

    async def tokenize(self, prompt: str) -> list[int]:
        """Encode text rendered by the model protocol."""
        result = await self.client.post(
            "/tokenize",
            body={"model": self.model, "prompt": prompt, "add_special_tokens": False},
            cast_to=dict[str, Any],
        )
        return result["tokens"]

    async def detokenize(self, token_ids: list[int]) -> str:
        result = await self.client.post(
            "/detokenize",
            body={"model": self.model, "tokens": token_ids},
            cast_to=dict[str, Any],
        )
        return result["prompt"]

    async def generate_tokens(
        self,
        token_ids: list[int],
        *,
        images: Sequence[str] = (),
        extra_body: dict | None = None,
    ) -> AsyncGenerator[tuple[list[int], str, str | None, int | None], None]:
        """Yield token IDs, text, finish reason and the first frame's image-expanded length."""
        body: dict[str, Any] = dict(
            model=self.model,
            token_ids=token_ids,
            sampling_params=dict(extra_body or {}, n=1, detokenize=True, skip_special_tokens=False),
            output_mode="text",
            stream=True,
        )
        if images:
            body["content_parts"] = [{"type": "image_url", "url": url} for url in images]
            body["stream_options"] = {"include_usage": True, "continuous_usage_stats": True}
        try:
            response = await self.client.post(
                "/inference/v1/generate",
                body=body,
                cast_to=dict[str, Any],
                stream=True,
                stream_cls=AsyncStream[dict[str, Any]],
            )
        except BadRequestError as error:
            if "maximum context length" in error.message:
                raise ContextError("The prompt exceeds the model's context window") from error
            raise
        first = True
        async with response:
            async for part in response:
                if not part.get("choices"):
                    continue
                if part.get("output_mode") != "text":
                    raise RuntimeError("Expected vLLM 0.32.0+ with text output enabled")
                choice = part["choices"][0]
                reason = choice.get("finish_reason")
                prompt_tokens = part["usage"]["prompt_tokens"] if first and images else None
                first = False
                yield choice.get("token_ids") or [], choice.get("text") or "", reason, prompt_tokens
                if reason:
                    return
        raise RuntimeError("Generation stream ended without a finish reason")
