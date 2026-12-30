"""Qwen protocols for interrupted replies and typed tool calls."""

# Adapted under Apache-2.0. See README.md for the source and changes.

import asyncio
import json
import re

from jinja2 import Template

from .base import ModelProtocol, parse_blocks, parse_json, preview_reply, templates

_TOOL_TAG = re.compile(r"</?tool_call\b")
_JSON_CALL = re.compile(r"\s*<tool_call>(.*?)</tool_call>\s*", re.DOTALL)
_FUNCTION = re.compile(
    r"<tool_call>\s*<function=([^>\s<]+)>\s*(.*?)</function>\s*</tool_call>\s*", re.DOTALL
)
_PARAMETER = re.compile(r"<parameter=([^>\s<]+)>(.*?)</parameter>\s*", re.DOTALL)


def _escape(text):
    # Jinja's tojson already escapes angle brackets in tool schemas.
    return re.sub(
        r"<(?=\||/?(?:tools|tool_response|tool_call|think|function|parameter)\b)", "\uff1c", text
    )


def _json_calls(text, *, tools):
    if not _TOOL_TAG.search(text):
        return []
    calls = []
    error = "Unexpected text outside JSON tool calls"
    for (body,) in parse_blocks(_JSON_CALL, text, error):
        match parse_json(body):
            case {"name": str(name), "arguments": dict(arguments)} if name:
                calls.append((name, arguments))
            case _:
                raise ValueError("Expected a tool name and an arguments object")
    return calls


def _argument(raw: str, kind):
    value = re.sub(r"\A\r?\n|\r?\n\Z", "", raw)
    if kind == "string":
        return value
    # Qwen3.5 can emit Python literals for booleans and null.
    if kind == "boolean" and value in ("True", "False"):
        return value == "True"
    if kind == "null" and value == "None":
        return None
    try:
        return parse_json(value)
    except json.JSONDecodeError:
        return value


def _nested_calls(text, *, tools):
    """Qwen3.5 and later use nested function and parameter tags."""
    first = _TOOL_TAG.search(text)
    if not first:
        return []
    functions = {tool["function"]["name"]: tool["function"] for tool in tools}
    calls = []
    error = "Malformed tool call or text between calls"
    for name, body in parse_blocks(_FUNCTION, text, error, first.start()):
        fields = functions.get(name, {}).get("parameters", {}).get("properties", {})
        arguments = {}
        for key, raw in parse_blocks(_PARAMETER, body, "Expected a parameter tag"):
            if key in arguments or re.search(r"</?(?:parameter|function|tool_call)\b", raw):
                raise ValueError("Duplicate or malformed parameter")
            arguments[key] = _argument(raw, fields.get(key, {}).get("type"))
        calls.append((name, arguments))
    return calls


class _QwenProtocol(ModelProtocol):
    """Shared Qwen turn boundaries, reasoning and tool handling."""

    chat_template: Template
    escape = staticmethod(_escape)
    image_marker = "<|vision_start|><|image_pad|><|vision_end|>"
    effort: str | None = None
    _calls = staticmethod(_nested_calls)

    def __init__(self, *, system: str = "", thinking: bool = True, effort: str | int | None = None):
        if effort is not None:
            raise ValueError(f"{type(self).__name__} does not support reasoning effort")
        self.system = system
        self.thinking = thinking
        self._lock = asyncio.Lock()
        self.assistant_header: list[int] = []
        self.stop_ids: set[int] = set()
        self._turn_end: list[int] = []

    async def _init_tokens(self, backend):
        """Resolve the model's special tokens once, including for concurrent sessions."""
        async with self._lock:
            if self.assistant_header:
                return
            ids = await backend.tokenize("<|endoftext|></think><tool_call></tool_call><|im_end|>\n")
            eos, self._think_end, self._call_start, self._call_end, end, newline = ids
            self.stop_ids = {eos, end}
            self._turn_end = [end, newline]
            header = self.render([], continuation=True, add_generation_prompt=True)
            self.assistant_header = await backend.tokenize(header)

    def input_prefix(self, history):
        if not history or history[-len(self._turn_end) :] == self._turn_end:
            return []
        if history[-1] in self.stop_ids:
            return self._turn_end[1:]
        return self._turn_end

    def render(self, messages, *, tools=(), **options) -> str:
        """Render a history or an incremental batch using the same model template."""
        return self.chat_template.render(
            messages=messages,
            system=_escape(self.system),
            tools=tools,
            enable_thinking=self.thinking,
            reasoning_effort=self.effort,
            **options,
        )

    async def encode(self, backend, history, events, tools) -> list[int]:
        messages = [self.message(event) for event in events]
        text = self.render(messages, tools=tools, continuation=bool(history), stream_input=True)
        await self._init_tokens(backend)
        return self.input_prefix(history) + await backend.tokenize(text)

    def split_reply(self, text: str) -> tuple[str, str | None]:
        """Return None for the answer while the reasoning block is incomplete."""
        text = text.rstrip().removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
        reasoning = ""
        if self.thinking:
            reasoning, closed, text = text.partition("</think>")
            if not closed:
                return reasoning.strip(), None
        return reasoning.strip(), text.strip()

    def preview(self, text: str) -> tuple[str, str | None]:
        return preview_reply(self.split_reply(text), "<tool_call>", "<|im_end|>", "<|endoftext|>")

    def calls(
        self, text: str, *, tools: list[dict], token_ids: list[int], start: int = 0
    ) -> list[tuple[str, dict]]:
        _, visible = self.split_reply(text)
        if visible is None:
            raise ValueError("Unfinished reasoning")
        calls = self._calls(visible, tools=tools)
        if not calls:
            return calls

        # Only special tokens can trigger tools, not a literal tag in the response.
        if not tools:
            raise ValueError("No tools were provided for this prompt")
        if self.thinking:
            start = token_ids.index(self._think_end, start) + 1
        token_ids = token_ids[start:]
        markers = (self._call_start, self._call_end)
        if any(token_ids.count(marker) != len(calls) for marker in markers):
            raise ValueError("Expected special tokens around each tool call")
        return calls


class Qwen3Protocol(_QwenProtocol):
    """Qwen3 uses JSON tool calls."""

    image_marker = None
    chat_template = templates.get_template("qwen3.jinja")
    _calls = staticmethod(_json_calls)


class Qwen3p5Protocol(_QwenProtocol):
    chat_template = templates.overlay().get_template("qwen3_vl.jinja", globals={"version": 35})


class Qwen3p6Protocol(_QwenProtocol):
    chat_template = templates.overlay().get_template("qwen3_vl.jinja", globals={"version": 36})


class Qwen3p8Protocol(_QwenProtocol):
    chat_template = templates.overlay().get_template("qwen3_vl.jinja", globals={"version": 38})

    def __init__(self, *, system: str = "", thinking: bool = True, effort: str | int | None = None):
        if not thinking and effort is not None:
            raise ValueError("Effort requires thinking to be enabled")
        if effort not in (None, "low", "medium", "xhigh"):
            raise ValueError("Qwen3.8 effort must be low, medium or xhigh")
        super().__init__(system=system, thinking=thinking)
        self.effort = (effort or "xhigh") if thinking else None
