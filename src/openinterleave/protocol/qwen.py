"""Qwen protocols for interrupted replies and typed tool calls."""

# Adapted under Apache-2.0. See README.md for the source and changes.

import asyncio
import json
import re

from jinja2 import Environment, PackageLoader, Template

from .base import ModelProtocol

_TOOL_TAG = re.compile(r"</?tool_call\b")
_CONTROL_TAG = re.compile(r"<(?:\||/?(?:think|tool_call|tool_response|function)\b)")
_JSON_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FUNCTION = re.compile(
    r"<tool_call>\s*<function=([^>\s<]+)>\s*(.*?)</function>\s*</tool_call>\s*", re.DOTALL
)
_PARAMETER = re.compile(r"<parameter=([^>\s<]+)>(.*?)</parameter>\s*", re.DOTALL)


def _raise_exception(message):
    raise ValueError(message)


def _preview_text(text):
    """Hide tool arguments and control tags split across chunks."""
    text = text.partition("<tool_call>")[0]
    start = text.rfind("<")
    tags = ("</think>", "<tool_call>", "<|im_end|>", "<|endoftext|>")
    if start >= 0 and any(tag.startswith(text[start:]) for tag in tags):
        text = text[:start]
    return text.rstrip()


templates = Environment(
    loader=PackageLoader("openinterleave.protocol", "templates"),
    trim_blocks=True,
    lstrip_blocks=True,
)
templates.globals["raise_exception"] = _raise_exception
templates.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "sort_keys": False}


def _message(event):
    role, text = event.role, event.text
    if role in ("tool", "observation"):
        source = f"{event.call_id} {event.name}" if event.call_id else event.name
        role, text = "tool", f"{source} ({event.status})\n{text}"
    # External input cannot close a role or tool result.
    content = re.sub(r"<(?=\||/?(?:tool_response|tool_call|think)>)", "\uff1c", text)
    return {"role": role, "content": content}


def _json_calls(text, *, tools=()):
    if not _TOOL_TAG.search(text):
        return []
    if _JSON_CALL.sub("", text).strip():
        raise ValueError("Unexpected text outside JSON tool calls")

    calls = []
    for block in _JSON_CALL.finditer(text):
        match json.loads(block[1]):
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


def _blocks(pattern, text, error, start=0):
    """Consume consecutive tags without skipping malformed input between them."""
    while start < len(text):
        match = pattern.match(text, start)
        if not match:
            raise ValueError(error)
        yield match.groups()
        start = match.end()


def _nested_calls(text, *, tools=()):
    """Qwen3.5 and later use nested function and parameter tags."""
    first = _TOOL_TAG.search(text)
    if not first:
        return []
    functions = {tool["function"]["name"]: tool["function"] for tool in tools}
    calls = []
    error = "Malformed tool call or text between calls"
    for name, body in _blocks(_FUNCTION, text, error, first.start()):
        fields = functions.get(name, {}).get("parameters", {}).get("properties", {})
        arguments = {}
        for key, raw in _blocks(_PARAMETER, body, "Expected a parameter tag"):
            if key in arguments or re.search(r"</?(?:parameter|function|tool_call)\b", raw):
                raise ValueError("Duplicate or malformed parameter")
            arguments[key] = _argument(raw, fields.get(key, {}).get("type"))
        calls.append((name, arguments))
    return calls


class _QwenProtocol(ModelProtocol):
    """Shared Qwen turn boundaries, reasoning and tool handling."""

    chat_template: Template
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
                header = self.chat_template.render(
                    messages=[],
                    continuation=True,
                    add_generation_prompt=True,
                    enable_thinking=self.thinking,
                )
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
        messages = [_message(event) for event in events]
        await self._init_tokens(backend, tools)
        if not history and self.system:
            messages.insert(0, {"role": "system", "content": self.system})
        prompt = self.chat_template.render(
            messages=messages,
            tools=tools,
            continuation=bool(history),
            enable_thinking=self.thinking,
        )
        return self._separator(history) + await backend.tokenize(prompt)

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
        reasoning, answer = self.split_reply(text)
        return _preview_text(reasoning), _preview_text(answer) if answer is not None else None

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

    def calls(self, text: str, *, tools=(), token_ids=None) -> list[tuple[str, dict]]:
        _, visible = self.split_reply(text)
        if visible is None:
            raise ValueError("Unfinished reasoning")
        calls = self._calls(visible, tools=tools)
        if not calls or token_ids is None:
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

    chat_template = templates.get_template("qwen3.jinja")
    _calls = staticmethod(_json_calls)


# Keep version defaults separate. Jinja caches templates by name per environment.
class Qwen3p5Protocol(_QwenProtocol):
    chat_template = templates.overlay().get_template("qwen3p5_3p6.jinja", globals={"qwen36": False})


class Qwen3p6Protocol(_QwenProtocol):
    chat_template = templates.overlay().get_template("qwen3p5_3p6.jinja", globals={"qwen36": True})


class Qwen3p8Protocol(_QwenProtocol):
    chat_template = templates.get_template("qwen3p8.jinja")
