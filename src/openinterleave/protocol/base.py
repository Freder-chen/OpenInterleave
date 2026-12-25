"""Shared vLLM rendering for model-specific input and output formats."""

import asyncio
from abc import ABC, abstractmethod

from ..backend import OpenAICompletionsBackend
from ..environment import Event


class ModelProtocol(ABC):
    """Input formatting and reply parsing for one served model."""

    def __init__(self, *, system: str = "", thinking: bool = True):
        self.system = system
        self.thinking = thinking
        self._lock = asyncio.Lock()
        self.assistant_header: list[int] = []
        self.stop_ids: set[int] = set()
        self._turn_end: list[int] = []

    async def encode(
        self,
        backend: OpenAICompletionsBackend,
        history: list[int],
        events: list[Event],
        tools: list[dict],
    ) -> list[int]:
        """Render the first input on vLLM. Later events only extend the existing tokens."""
        async with self._lock:
            if not self.assistant_header:
                await self._load_tokens(backend)

        if history:
            if not events:
                # Continuing after a tool call needs only the cached turn separator.
                return self._turn_end[1:] if history[-1] in self.stop_ids else self._turn_end
            return await backend.tokenize(self._suffix(history, events))

        messages = []
        if self.system:
            messages.append({"role": "system", "content": self.system})
        for event in events:
            message = {"role": event.role, "content": self._content(event)}
            if event.call_id is not None:
                message["tool_call_id"] = event.call_id
            messages.append(message)
        ids = await backend.tokenize(
            messages=messages,
            tools=tools or None,
            add_generation_prompt=True,
            chat_template_kwargs={"enable_thinking": self.thinking},
        )
        # More events can arrive before decoding. Only start the assistant when needed.
        size = len(self.assistant_header)
        if not size or ids[-size:] != self.assistant_header:
            raise ValueError("The server chat template does not match the configured protocol")
        return ids[:-size]

    def calls(self, text: str) -> list[tuple[str, dict]]:
        """Only complete replies can start tools."""
        visible = self.visible_text(text)
        if visible is None:
            raise ValueError("Unfinished reasoning")
        return self._calls(visible)

    @abstractmethod
    def visible_text(self, text: str) -> str | None: ...

    @abstractmethod
    async def _load_tokens(self, backend: OpenAICompletionsBackend) -> None: ...

    @abstractmethod
    def _content(self, event: Event) -> str: ...

    @abstractmethod
    def _suffix(self, history: list[int], events: list[Event]) -> str: ...

    @abstractmethod
    def _calls(self, text: str) -> list[tuple[str, dict]]: ...
