"""DeepSeek V4.1 chat turns and DSML tool calls on vLLM."""

# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the vLLM project.
# Adapted from vllm/tokenizers/deepseek_v41_encoding.py for incremental input.

import asyncio
import json
import re

from .base import ModelProtocol, event_text, parse_blocks, preview_reply, templates

_EFFORT = {"low": 50, "high": 75, "xhigh": 75, "max": 100}
# V4.1 uses fullwidth bars and a space between DSML and the tag name.
_BOS = "<｜begin▁of▁sentence｜>"
_EOS = "<｜end▁of▁sentence｜>"
_USER = "<｜User｜>"
_ASSISTANT = "<｜Assistant｜>"
_DSML = "｜DSML｜"
_CALLS = re.compile(r"<｜DSML｜ (?:tool_)?calls>(.*?)</｜DSML｜ calls>", re.DOTALL)
_INVOKE = re.compile(r'<｜DSML｜ invoke name="([^"<>\s]+)">(.*?)</｜DSML｜ invoke>\s*', re.DOTALL)
_PARAMETER = re.compile(
    r'<｜DSML｜ parameter name="([^"<>\s]+)" string="(true|false)">(.*?)</｜DSML｜ parameter>\s*',
    re.DOTALL,
)


def _escape(text):
    # The plain tokenizer recognizes special tokens even inside quoted text.
    text = re.sub(r"<(?=｜|/?(?:think|tool_result)>)", "\uff1c", text)
    return text.replace(_DSML, "|DSML|")


def _schema(function):
    # Match vLLM's field order and its handling of missing descriptions.
    fields = {"name": function["name"], "description": None, "parameters": None, **function}
    if fields["description"] is None:
        del fields["description"]
    return _escape(json.dumps(fields, ensure_ascii=False))


class DeepSeekV4p1Protocol(ModelProtocol):
    """Group text and tool results in one user turn until the assistant starts."""

    system_template = templates.get_template("deepseek_v4p1.jinja")

    def __init__(self, *, system: str = "", thinking: bool = True, effort: str | int | None = None):
        # Use thinking=False to disable reasoning. The served model defaults to high.
        if effort in (None, "none"):
            effort = "high"
        if isinstance(effort, str):
            effort = _EFFORT.get(effort)
        if type(effort) is not int or not 1 <= effort <= 100:
            raise ValueError("Expected low, high, xhigh, max, none or an integer from 1 to 100")
        self.system = system
        self.thinking = thinking
        self.effort = effort if thinking else None
        self.stop_ids: set[int] = set()
        self.assistant_header: list[int] = []
        self._call_end: list[int] = []
        self._lock = asyncio.Lock()

    async def _init_tokens(self, backend, tools):
        async with self._lock:
            if not self.assistant_header:
                markers = _BOS + _EOS + _USER + _ASSISTANT + "<think></think>" + _DSML + "\n\n"
                ids = await backend.tokenize(markers)
                if len(ids) != 8 or len(set(ids)) != 8:
                    raise ValueError("Expected the deepseek_v41 tokenizer")
                self.bos, self.eos, self.user, self.assistant = ids[:4]
                think, self.think_end, self.dsml, self.separator = ids[4:]
                self.stop_ids = {self.eos}
                self.assistant_header = [self.assistant, think if self.thinking else self.think_end]
            if tools and not self._call_end:
                self._call_end = await backend.tokenize("</｜DSML｜ calls>")

    async def encode(self, backend, history, events, tools) -> list[int]:
        await self._init_tokens(backend, tools)
        parts = []
        for event in events:
            text = _escape(event_text(event))
            parts.append(text if event.role == "user" else f"<tool_result>{text}</tool_result>")
        content = "\n\n".join(parts)
        if not history:
            prefix = self.system_template.render(
                system=_escape(self.system),
                effort=self.effort,
                schemas=[_schema(t["function"]) for t in tools],
            )
            ids = await backend.tokenize(prefix + _USER + content)
            if not ids or ids[0] != self.bos:
                raise ValueError("Missing DeepSeek start token")
            return ids

        # Keep the boundary separate so leading whitespace cannot change its tokens.
        ids = await backend.tokenize(content)
        for token in reversed(history):
            if token == self.user:
                return [self.separator] + ids
            if token == self.eos:
                return [self.user] + ids
            if token == self.assistant:
                break
        return [self.eos, self.user] + ids

    def start_reply(self, history):
        return self.assistant_header

    def split_reply(self, text: str, *, plain_text: bool = False) -> tuple[str, str | None]:
        text = text.rstrip().removesuffix(_EOS).strip()
        reasoning = ""
        if self.thinking:
            reasoning, closed, text = text.partition("</think>")
            if not closed:
                return reasoning.strip(), None
        if plain_text and re.search(r"｜DSML｜|<｜|</?(?:think|tool_result)>", text):
            raise ValueError("Expected a plain text reply")
        return reasoning.strip(), text.strip()

    def preview(self, text: str) -> tuple[str, str | None]:
        return preview_reply(self.split_reply(text), "<｜DSML｜", _EOS)

    def has_tool_call(self, token_ids, start):
        # Each DSML tag shares one marker. Only the outer closing tag ends the block.
        if not self._call_end:
            return False
        try:
            if self.thinking:
                start = token_ids.index(self.think_end, start) + 1
            start = token_ids.index(self.dsml, start) + 1
            while True:
                i = token_ids.index(self._call_end[0], start)
                if token_ids[i : i + len(self._call_end)] == self._call_end:
                    return True
                start = i + 1
        except ValueError:
            return False

    def calls(
        self, text: str, *, tools: list[dict], token_ids: list[int]
    ) -> list[tuple[str, dict]]:
        _, answer = self.split_reply(text)
        if answer is None:
            raise ValueError("Unfinished reasoning")
        if _DSML not in answer:
            return []
        if self.thinking:
            token_ids = token_ids[token_ids.index(self.think_end) + 1 :]
        if token_ids.count(self.dsml) != answer.count(_DSML):
            raise ValueError("Expected special tokens for DSML calls")

        # A short explanation may precede the calls. Nothing may follow the block.
        start = answer.index(_DSML) - 1
        block = _CALLS.fullmatch(answer, start)
        if not block or "<think>" in answer or "</think>" in answer:
            raise ValueError("Expected a complete DSML calls block")
        calls = []
        for name, params in parse_blocks(_INVOKE, block[1].strip(), "Expected a DSML invoke tag"):
            arguments = {}
            for key, string, value in parse_blocks(
                _PARAMETER, params.strip(), "Expected a DSML parameter tag"
            ):
                if key in arguments or _DSML in value:
                    raise ValueError("Duplicate or malformed DSML parameter")
                arguments[key] = value if string == "true" else json.loads(value)
            calls.append((name, arguments))
        if not calls:
            raise ValueError("Empty DSML calls block")
        return calls
