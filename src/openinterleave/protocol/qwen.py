"""Qwen3 ChatML, reasoning blocks and JSON tool calls."""

import json
from itertools import groupby
from operator import attrgetter

from .base import ModelProtocol


def _escape(text):
    # External data cannot insert a ChatML role boundary or close a tool result.
    return (
        text.replace("<|", "\uff1c|")
        .replace("<tool_response>", "\uff1ctool_response>")
        .replace("</tool_response>", "\uff1c/tool_response>")
    )


class QwenProtocol(ModelProtocol):
    """Qwen3 ChatML. vLLM renders the first turn, then only new input is encoded."""

    async def _load_tokens(self, backend):
        header = "<|im_start|>assistant\n"
        if not self.thinking:
            header += "<think>\n\n</think>\n\n"
        ids = await backend.tokenize("<|endoftext|><|im_end|>\n" + header)
        eos, end, newline, *self.assistant_header = ids
        self.stop_ids = {eos, end}
        self._turn_end = [end, newline]

    def _content(self, event):
        if event.role == "user":
            return _escape(event.text)
        payload = dict(call_id=event.call_id, name=event.name, result=event.text)
        return _escape(json.dumps(payload, ensure_ascii=False))

    def _suffix(self, history, events):
        parts = []
        if history[-1] in self.stop_ids:
            parts.append("\n")
        elif history[-2:] != self._turn_end:
            parts.append("<|im_end|>\n")

        for role, group in groupby(events, attrgetter("role")):
            if role == "tool":
                content = "\n".join(
                    f"<tool_response>\n{self._content(e)}\n</tool_response>" for e in group
                )
                parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
            else:
                for event in group:
                    parts.append(f"<|im_start|>user\n{self._content(event)}<|im_end|>\n")
        return "".join(parts)

    def visible_text(self, text):
        """Hide incomplete reasoning as well as the final stop marker."""
        text = text.removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
        text = text.rpartition("</think>")[-1].strip()
        return None if text.startswith("<think>") else text

    def _calls(self, text):
        """Read all JSON tool blocks from one completed reply before dispatch."""
        # Qwen can emit visible text before the first call. Only consecutive
        # complete calls are allowed after that point.
        prefix, opening, body = text.partition("<tool_call>")
        if "</tool_call>" in prefix or "<think>" in prefix:
            raise ValueError("Malformed tool call or reasoning block")
        if not opening:
            return []
        calls = []
        decoder = json.JSONDecoder()
        while True:
            body = body.lstrip()
            call, end = decoder.raw_decode(body)
            rest = body[end:].lstrip()
            if (
                not rest.startswith("</tool_call>")
                or not isinstance(call, dict)
                or set(call) != {"name", "arguments"}
                or not isinstance(call["name"], str)
                or not isinstance(call["arguments"], dict)
            ):
                raise ValueError("Invalid tool call")
            calls.append((call["name"], call["arguments"]))
            text = rest.removeprefix("</tool_call>").lstrip()
            if not text:
                return calls
            if not text.startswith("<tool_call>"):
                raise ValueError("Unexpected text after a tool call")
            body = text.removeprefix("<tool_call>")
