"""DeepSeek V4.1 chat turns and DSML tool calls on vLLM."""

# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the vLLM project.
# Adapted from vllm/tokenizers/deepseek_v41_encoding.py for incremental input.

import asyncio
import json
import re

from .base import ModelProtocol, parse_blocks, parse_json, preview_reply, templates

_EFFORT = {"low": 50, "high": 75, "xhigh": 75, "max": 100}
# V4.1 uses fullwidth bars and a space between DSML and the tag name.
_BOS = "<｜begin▁of▁sentence｜>"
_EOS = "<｜end▁of▁sentence｜>"
_USER = "<｜User｜>"
_ASSISTANT = "<｜Assistant｜>"
_DSML = "｜DSML｜"
_CALLS = re.compile(r"<｜DSML｜ calls>(.*?)</｜DSML｜ calls>", re.DOTALL)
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
    image_marker = "\n\n<｜deepseek_image｜>"
    escape = staticmethod(_escape)

    def __init__(self, *, system: str = "", thinking: bool = True, effort: str | int | None = None):
        if not thinking and effort is not None:
            raise ValueError("Effort requires thinking to be enabled")
        if effort is None:
            effort = _EFFORT["high"]
        elif isinstance(effort, str):
            effort = int(effort) if effort.isdecimal() else _EFFORT.get(effort)
        if type(effort) is not int or not 1 <= effort <= 100:
            raise ValueError("Expected low, high, xhigh, max or an integer from 1 to 100")
        self.system = system
        self.thinking = thinking
        self.effort = effort if thinking else None
        self.stop_ids: set[int] = set()
        self.assistant_header: list[int] = []
        self._lock = asyncio.Lock()

    async def _init_tokens(self, backend):
        async with self._lock:
            if self.assistant_header:
                return
            markers = _BOS + _EOS + _USER + _ASSISTANT + "<think></think>" + _DSML + "\n\n"
            ids = await backend.tokenize(markers)
            if len(ids) != 8 or len(set(ids)) != 8:
                raise ValueError("Expected the deepseek_v41 tokenizer")
            self.bos, self.eos, self.user, self.assistant = ids[:4]
            think, self.think_end, self.dsml, self.separator = ids[4:]
            self.stop_ids = {self.eos}
            self.assistant_header = [self.assistant, think if self.thinking else self.think_end]

    def system_prompt(self, tools):
        return self.system_template.render(
            system=_escape(self.system),
            effort=self.effort,
            schemas=[_schema(t["function"]) for t in tools],
        )

    async def encode(self, backend, history, events, tools) -> list[int]:
        await self._init_tokens(backend)
        parts = []
        for event in events:
            message = self.message(event)
            text = message["content"]
            parts.append(
                text if message["role"] == "user" else f"<tool_result>{text}</tool_result>"
            )
        content = "\n\n".join(parts)
        if not history:
            ids = await backend.tokenize(self.system_prompt(tools) + _USER + content)
            if not ids or ids[0] != self.bos:
                raise ValueError("Missing DeepSeek start token")
            return ids

        # Keep the boundary separate so leading whitespace cannot change its tokens.
        return self.input_prefix(history) + await backend.tokenize(content)

    def input_prefix(self, history):
        for token in reversed(history):
            if token == self.user:
                return [self.separator]
            if token == self.eos:
                return [self.user]
            if token == self.assistant:
                break
        return [self.eos, self.user]

    def split_reply(self, text: str) -> tuple[str, str | None]:
        text = text.rstrip().removesuffix(_EOS).strip()
        reasoning = ""
        if self.thinking:
            reasoning, closed, text = text.partition("</think>")
            if not closed:
                return reasoning.strip(), None
        return reasoning.strip(), text.strip()

    def preview(self, text: str) -> tuple[str, str | None]:
        return preview_reply(self.split_reply(text), "<｜DSML｜", _EOS)

    def calls(
        self, text: str, *, tools: list[dict], token_ids: list[int], start: int = 0
    ) -> list[tuple[str, dict]]:
        _, answer = self.split_reply(text)
        if answer is None:
            raise ValueError("Unfinished reasoning")
        if _DSML not in answer:
            return []
        if self.thinking:
            start = token_ids.index(self.think_end, start) + 1
        if token_ids[start:].count(self.dsml) != answer.count(_DSML):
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
                arguments[key] = value if string == "true" else parse_json(value)
            calls.append((name, arguments))
        if not calls:
            raise ValueError("Empty DSML calls block")
        return calls
