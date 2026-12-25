"""Tokenization and token-level generation on the same vLLM server."""

from typing import Any

from openai import AsyncOpenAI


class OpenAICompletionsBackend:
    """Return sampled IDs and the server's stop signal, even when it omits EOS."""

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
        """Render chat messages or encode a raw suffix without adding another BOS."""
        if prompt is not None:
            options["prompt"] = prompt
        # vLLM mounts both tokenizer routes one level above the OpenAI base URL.
        result = await self.client.post(
            "../tokenize",
            body={"model": self.model, "add_special_tokens": False, **options},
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
        self, token_ids: list[int], *, max_tokens: int, extra_body: dict | None = None
    ) -> tuple[list[int], bool]:
        response = await self.client.completions.create(
            model=self.model,
            prompt=token_ids,
            max_tokens=max_tokens,
            extra_body=dict(extra_body or {}, add_special_tokens=False, return_token_ids=True),
        )
        choice: Any = response.choices[0]  # vLLM adds token_ids to CompletionChoice.
        return choice.token_ids, choice.finish_reason == "stop"
