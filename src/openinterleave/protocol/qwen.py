"""Qwen protocols for interrupted replies and typed tool calls."""

# Adapted under Apache-2.0. See README.md for the source and changes.

import asyncio
import json
import re

from jinja2 import Template

from .base import ModelProtocol, event_text, parse_blocks, preview_reply, templates

_TOOL_TAG = re.compile(r"</?tool_call\b")
_CONTROL_TAG = re.compile(r"<(?:\||/?(?:think|tool_call|tool_response|function)\b)")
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


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field in JSON tool call")
    return obj


def _json_calls(text, *, tools):
    if not _TOOL_TAG.search(text):
        return []
    calls = []
    error = "Unexpected text outside JSON tool calls"
    for (body,) in parse_blocks(_JSON_CALL, text, error):
        match json.loads(body, object_pairs_hook=_unique_object):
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
        return json.loads(value)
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

    system_template: Template
    effort: str | None = None
    _trim = True
    _requires_user = True
    _calls = staticmethod(_nested_calls)

    def __init__(self, *, system: str = "", thinking: bool = True):
        self.system = system
        self.thinking = thinking
        self._lock = asyncio.Lock()
        self.assistant_header: list[int] = []
        self.stop_ids: set[int] = set()
        self._turn_end: list[int] = []
        self._call_start = None

    async def _init_tokens(self, backend, tools):
        """Resolve special tokens once per model, even when sessions start concurrently."""
        async with self._lock:
            if not self.assistant_header:
                [eos] = await backend.tokenize("<|endoftext|>")
                [end] = await backend.tokenize("<|im_end|>")
                self.stop_ids = {eos, end}
                self._turn_end = await backend.tokenize("<|im_end|>\n")
                header = "<|im_start|>assistant\n<think>\n"
                if not self.thinking:
                    header += "\n</think>\n\n"
                self.assistant_header = await backend.tokenize(header)
            if tools and self._call_start is None:
                if self.thinking:
                    [self._think_end] = await backend.tokenize("</think>")
                [self._call_end] = await backend.tokenize("</tool_call>")
                [self._call_start] = await backend.tokenize("<tool_call>")

    def _separator(self, history):
        if not history or history[-len(self._turn_end) :] == self._turn_end:
            return []
        if history[-1] in self.stop_ids:
            return self._turn_end[1:]
        return self._turn_end

    async def encode(self, backend, history, events, tools) -> list[int]:
        parts = []
        if not history:
            if self._requires_user and not any(event.role == "user" for event in events):
                raise ValueError("No user query found in messages.")
            parts.append(
                self.system_template.render(
                    system=_escape(self.system), tools=tools, effort=self.effort
                )
            )

        for i, event in enumerate(events):
            text = _escape(event_text(event))
            if self._trim:
                text = text.strip()
            if event.role == "user":
                parts.append(f"<|im_start|>user\n{text}<|im_end|>\n")
                continue

            # Consecutive tool results and observations share a single user turn.
            if i == 0 or events[i - 1].role == "user":
                parts.append("<|im_start|>user")
            parts.append(f"\n<tool_response>\n{text}\n</tool_response>")
            if i + 1 == len(events) or events[i + 1].role == "user":
                parts.append("<|im_end|>\n")

        await self._init_tokens(backend, tools)
        return self._separator(history) + await backend.tokenize("".join(parts))

    def start_reply(self, history):
        return self._separator(history) + self.assistant_header

    def split_reply(self, text: str, *, plain_text: bool = False) -> tuple[str, str | None]:
        """Return None for the answer while the reasoning block is incomplete."""
        text = text.rstrip().removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
        reasoning = ""
        if self.thinking:
            reasoning, closed, text = text.partition("</think>")
            if not closed:
                return reasoning.strip(), None
        elif plain_text:
            text = re.sub(r"^<think>\s*</think>\s*", "", text)
        if plain_text and _CONTROL_TAG.search(text):
            raise ValueError("Expected a plain text reply")
        return reasoning.strip(), text.strip()

    def preview(self, text: str) -> tuple[str, str | None]:
        return preview_reply(self.split_reply(text), "<tool_call>", "<|im_end|>", "<|endoftext|>")

    def has_tool_call(self, token_ids, start):
        # A stream can be interrupted after a tool block but before the turn ends.
        if self._call_start is None:
            return False
        try:
            if self.thinking:
                start = token_ids.index(self._think_end, start) + 1
            start = token_ids.index(self._call_start, start)
            token_ids.index(self._call_end, start + 1)
            return True
        except ValueError:
            return False

    def calls(
        self, text: str, *, tools: list[dict], token_ids: list[int]
    ) -> list[tuple[str, dict]]:
        _, visible = self.split_reply(text)
        if visible is None:
            raise ValueError("Unfinished reasoning")
        calls = self._calls(visible, tools=tools)
        if not calls:
            return calls

        # Only special tokens can trigger tools, not a literal tag in the response.
        if self._call_start is None:
            raise ValueError("No tools were provided for this prompt")
        if self.thinking:
            token_ids = token_ids[token_ids.index(self._think_end) + 1 :]
        markers = (self._call_start, self._call_end)
        if any(token_ids.count(marker) != len(calls) for marker in markers):
            raise ValueError("Expected special tokens around each tool call")
        return calls


class Qwen3Protocol(_QwenProtocol):
    """Qwen3 uses JSON tool calls."""

    system_template = templates.get_template("qwen3.jinja")
    _trim = False
    _requires_user = False
    _calls = staticmethod(_json_calls)


class Qwen3p5Protocol(_QwenProtocol):
    system_template = templates.get_template("qwen3p5_3p6.jinja")
    _requires_user = False


class Qwen3p6Protocol(_QwenProtocol):
    system_template = templates.get_template("qwen3p5_3p6.jinja")


class Qwen3p8Protocol(_QwenProtocol):
    system_template = templates.get_template("qwen3p8.jinja")

    def __init__(self, *, system: str = "", thinking: bool = True, effort: str = "xhigh"):
        if effort not in ("low", "medium", "xhigh"):
            raise ValueError("Qwen3.8 effort must be low, medium or xhigh")
        super().__init__(system=system, thinking=thinking)
        self.effort = effort if thinking else None
