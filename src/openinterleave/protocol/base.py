"""Model interface for streaming, tool calls and context compaction."""

import json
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


def _reject(message):
    raise ValueError(message)


templates.globals["raise_exception"] = _reject


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field in JSON tool call")
    return obj


def parse_json(text: str):
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject)


templates.filters["fromjson"] = parse_json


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

    assistant_header: list[int]
    stop_ids: set[int]
    image_marker: str | None = None
    thinking: bool
    tool_tag: str
    end_tags: tuple[str, ...]

    @staticmethod
    def escape(text: str) -> str: ...

    def message(self, event: Event) -> dict[str, str]:
        if event.role == "user":
            return {"role": "user", "content": self.escape(event.text)}
        source = f"{event.call_id} {event.name}" if event.call_id else event.name
        text = self.escape(f"{source} ({event.status})\n{event.text}")
        if event.images:
            if not self.image_marker:
                raise ValueError("The selected protocol does not support images")
            text = text.rstrip() + self.image_marker * len(event.images)
            if event.role == "observation":
                return {"role": "user", "content": f"Observation from {text}"}
        return {"role": "tool", "content": text}

    def input_prefix(self, history: list[int]) -> list[int]:
        """Separate the next input from an existing conversation."""
        ...

    async def encode(
        self,
        backend: VLLMBackend,
        history: list[int],
        events: list[Event],
        tools: list[dict],
    ) -> list[int]:
        """Encode the new input and initialize assistant_header for the next reply."""
        ...

    def is_stop(self, token_ids: list[int], reason: str | None = None) -> bool:
        return reason == "stop" or bool(token_ids and token_ids[-1] in self.stop_ids)

    def split_reply(self, text: str) -> tuple[str, str | None]:
        """Return the reasoning and answer, or None for an unfinished answer."""
        text = text.rstrip()
        for tag in self.end_tags:
            text = text.removesuffix(tag)
        if not self.thinking:
            return "", text.strip()
        reasoning, closed, answer = text.partition("</think>")
        return reasoning.strip(), answer.strip() if closed else None

    def preview(self, text: str) -> tuple[str, str | None]:
        """Hide tool arguments and control tags split across streamed chunks."""
        tags = (self.tool_tag, "</think>", *self.end_tags)

        def visible(part: str) -> str:
            part = part.partition(self.tool_tag)[0]
            start = part.rfind("<")
            if start >= 0 and any(tag.startswith(part[start:]) for tag in tags):
                part = part[:start]
            return part.rstrip()

        reasoning, answer = self.split_reply(text)
        return visible(reasoning), visible(answer) if answer is not None else None

    def calls(
        self, text: str, *, tools: list[dict], token_ids: list[int], start: int = 0
    ) -> list[tuple[str, dict]]: ...
