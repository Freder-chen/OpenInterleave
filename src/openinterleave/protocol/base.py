"""OpenRLHF-Agent rendering adapted to append new text to a token history."""

# Adapted from OpenRLHF-Agent under Apache-2.0 (see LICENSE in the project root).
# https://github.com/Freder-chen/OpenRLHF-Agent/tree/9cf4e7090706911b4860667edebd43327605fbd6/src/openrlhf_agent/model/protocols

import asyncio
import re
from abc import ABC, abstractmethod

from jinja2 import Environment, PackageLoader, Template


def _raise_exception(message):
    raise ValueError(message)


templates = Environment(
    loader=PackageLoader("openinterleave.protocol", "templates"),
    trim_blocks=True,
    lstrip_blocks=True,
)
templates.globals["raise_exception"] = _raise_exception
templates.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "sort_keys": False}


class ModelProtocol(ABC):
    """One protocol instance per served model. The runtime owns the token history."""

    def __init__(self, *, system: str = "", thinking: bool = True):
        self.system = system
        self.thinking = thinking
        self._lock = asyncio.Lock()
        self.assistant_header: list[int] = []
        self.stop_ids: set[int] = set()
        self._turn_end: list[int] = []

    @abstractmethod
    async def encode(self, backend, history, events, tools) -> list[int]: ...

    def calls(self, text: str, *, tools=(), token_ids=None) -> list[tuple[str, dict]]:
        visible = self.visible_text(text)
        if visible is None:
            raise ValueError("Unfinished reasoning")
        return self._calls(visible, tools=tools)

    @abstractmethod
    def visible_text(self, text: str) -> str | None: ...

    @abstractmethod
    def _calls(self, text: str, *, tools=()) -> list[tuple[str, dict]]: ...


class CompletionProtocol(ModelProtocol):
    """Render the first user prompt and subsequent feedback with the same Jinja template."""

    chat_template: Template

    def __init__(self, *, system: str = "", thinking: bool = True):
        super().__init__(system=system, thinking=thinking)
        # A tool-only batch needs a preceding user turn. Render this once and
        # remove it, including any default system instructions, from every suffix.
        self._context = [{"role": "user", "content": ""}]
        self._prefix = self.render(self._context)
        full = self.render(self._context, add_generation_prompt=True)
        self.generation_prompt = full.removeprefix(self._prefix)
        if not self.generation_prompt or not full.startswith(self._prefix):
            raise ValueError("Expected the template to append an assistant header")
        self._call_start = None

    def render(self, messages, *, tools=None, add_generation_prompt=False) -> str:
        return self.chat_template.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=self.thinking,
        )

    def render_feedback(self, messages) -> str:
        after = self.render(self._context + messages)
        if not after.startswith(self._prefix):
            raise ValueError("Chat template rewrote the feedback prefix")
        return after[len(self._prefix) :]

    async def encode(self, backend, history, events, tools):
        messages = []
        for event in events:
            text = event.text
            if event.role == "tool":
                # Concurrent calls may finish in a different order than they were requested.
                text = f"{event.call_id} {event.name} ({event.status})\n{text}"
            # External input cannot close a role or tool result.
            content = re.sub(r"<(?=\||/?(?:tool_response|tool_call|think)>)", "\uff1c", text)
            messages.append({"role": event.role, "content": content})
        if not history and self.system:
            messages.insert(0, {"role": "system", "content": self.system})

        async with self._lock:
            if not self.assistant_header:
                [eos] = await backend.tokenize("<|endoftext|>")
                [end] = await backend.tokenize("<|im_end|>")
                self.stop_ids = {eos, end}
                self._turn_end = await backend.tokenize("<|im_end|>\n")
                self.assistant_header = await backend.tokenize(self.generation_prompt)
            if tools and self._call_start is None:
                if self.thinking:
                    [self._think_end] = await backend.tokenize("</think>")
                [self._call_end] = await backend.tokenize("</tool_call>")
                [self._call_start] = await backend.tokenize("<tool_call>")

        if not history:
            return await backend.tokenize(self.render(messages, tools=tools))

        # Never render the sampled prefix again, even for a half-finished reply.
        if history[-len(self._turn_end) :] == self._turn_end:
            separator = []
        elif history[-1] in self.stop_ids:
            separator = self._turn_end[1:]
        else:
            separator = self._turn_end
        if not messages:
            return separator
        return separator + await backend.tokenize(self.render_feedback(messages))

    def split_reply(self, text):
        """Return None for the answer while the reasoning block is incomplete."""
        text = text.rstrip().removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
        if not self.thinking:
            return "", text.strip()
        reasoning, closed, answer = text.partition("</think>")
        return reasoning.strip(), answer.strip() if closed else None

    def visible_text(self, text):
        return self.split_reply(text)[1]

    def calls(self, text, *, tools=(), token_ids=None):
        calls = super().calls(text, tools=tools)
        if calls and token_ids is not None:
            # Only special tokens can trigger tools, not a literal tag in the response.
            if self._call_start is None:
                raise ValueError("No tools were provided for this prompt")
            if self.thinking:
                token_ids = token_ids[token_ids.index(self._think_end) + 1 :]
            markers = (self._call_start, self._call_end)
            if any(token_ids.count(marker) != len(calls) for marker in markers):
                raise ValueError("Expected special tokens around each tool call")
        return calls
