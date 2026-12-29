"""Model interface for streaming, tool calls and context compaction."""

from typing import Protocol

from jinja2 import Environment, PackageLoader

from ..backend import VLLMBackend
from ..environment import Event

templates = Environment(
    loader=PackageLoader("openinterleave.protocol", "templates"),
    trim_blocks=True,
    lstrip_blocks=True,
)
templates.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "sort_keys": False}


def event_text(event: Event) -> str:
    if event.role == "user":
        return event.text
    source = f"{event.call_id} {event.name}" if event.call_id else event.name
    return f"{source} ({event.status})\n{event.text}"


def preview_reply(parts: tuple[str, str | None], tool_tag: str, *end_tags: str):
    """Hide tool arguments and control tags split across streamed chunks."""
    tags = (tool_tag, "</think>", *end_tags)

    def visible(part: str) -> str:
        part = part.partition(tool_tag)[0]
        start = part.rfind("<")
        if start >= 0 and any(tag.startswith(part[start:]) for tag in tags):
            part = part[:start]
        return part.rstrip()

    reasoning, answer = parts
    return visible(reasoning), visible(answer) if answer is not None else None


def parse_blocks(pattern, text, error, start=0):
    """Read consecutive tool tags. Reject the whole batch if any tag is malformed."""
    while start < len(text):
        match = pattern.match(text, start)
        if not match:
            raise ValueError(error)
        yield match.groups()
        start = match.end()


class ModelProtocol(Protocol):
    """Encode new input and interpret model output without rewriting session history."""

    stop_ids: set[int]

    async def encode(
        self,
        backend: VLLMBackend,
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
        """Return the displayable part of an unfinished reply."""
        ...

    def has_tool_call(self, token_ids: list[int], start: int) -> bool:
        """Check for a closed tool block in an interrupted reply."""
        ...

    def calls(
        self, text: str, *, tools: list[dict], token_ids: list[int]
    ) -> list[tuple[str, dict]]: ...
