"""Model interface for streaming, tool calls and context compaction."""

from typing import Protocol, runtime_checkable

from ..backend import OpenAICompletionsBackend
from ..environment import Event


@runtime_checkable
class ModelProtocol(Protocol):
    """Encode new input and interpret model output without rewriting session history."""

    stop_ids: set[int]

    async def encode(
        self,
        backend: OpenAICompletionsBackend,
        history: list[int],
        events: list[Event],
        tools: list[dict],
    ) -> list[int]:
        """Encode only the new input. Use start_reply to append the assistant header."""
        ...

    def start_reply(self, history: list[int]) -> list[int]: ...

    def split_reply(self, text: str, *, plain_text: bool = False) -> tuple[str, str | None]:
        """Split reasoning from the answer. In plain-text mode, reject model control tags."""
        ...

    def preview(self, text: str) -> tuple[str, str | None]:
        """Return displayable reasoning and answer text while a reply is in progress."""
        ...

    def calls(
        self, text: str, *, tools: list[dict], token_ids: list[int]
    ) -> list[tuple[str, dict]]: ...
