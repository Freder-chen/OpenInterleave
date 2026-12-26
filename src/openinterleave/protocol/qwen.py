"""OpenRLHF-Agent Qwen protocols adapted for interrupted replies and typed tools."""

# Adapted from OpenRLHF-Agent under Apache-2.0.
# The Qwen chat templates are copied unchanged.
# https://github.com/Freder-chen/OpenRLHF-Agent/tree/9cf4e7090706911b4860667edebd43327605fbd6/src/openrlhf_agent/model/protocols

import json
import re

from .base import CompletionProtocol, templates

_JSON_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FUNCTION = re.compile(
    r"<tool_call>\s*<function=([^>\s<]+)>\s*(.*?)</function>\s*</tool_call>\s*", re.DOTALL
)
_PARAMETER = re.compile(r"<parameter=([^>\s<]+)>(.*?)</parameter>\s*", re.DOTALL)


class Qwen3Protocol(CompletionProtocol):
    """Qwen3 uses JSON tool calls and prefills <think> when thinking is enabled."""

    chat_template = templates.get_template("qwen3.jinja")

    def _calls(self, text, *, tools=()):
        if "<tool_call" not in text and "</tool_call" not in text:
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


class _NestedTagProtocol(CompletionProtocol):
    """Qwen3.5 and later use nested function and parameter tags."""

    def _calls(self, text, *, tools=()):
        first = re.search(r"</?tool_call\b", text)
        if not first:
            return []
        functions = {tool["function"]["name"]: tool["function"] for tool in tools}
        calls = []
        pos = first.start()
        while pos < len(text):
            match = _FUNCTION.match(text, pos)
            if not match:
                raise ValueError("Malformed tool call or text between calls")
            name, body = match.groups()
            fields = functions.get(name, {}).get("parameters", {}).get("properties", {})
            arguments = {}
            cursor = 0
            while cursor < len(body):
                parameter = _PARAMETER.match(body, cursor)
                if not parameter:
                    raise ValueError("Expected a parameter tag")
                key, raw = parameter.groups()
                if key in arguments or re.search(r"</?(?:parameter|function|tool_call)\b", raw):
                    raise ValueError("Duplicate or malformed parameter")
                value = re.sub(r"\A\r?\n|\r?\n\Z", "", raw)
                kind = fields.get(key, {}).get("type")
                # Qwen3.5 renders booleans and null as Python literals.
                if kind == "boolean" and value in ("True", "False"):
                    value = value == "True"
                elif kind == "null" and value == "None":
                    value = None
                elif kind != "string":
                    try:
                        value = json.loads(value)
                    except json.JSONDecodeError:
                        pass  # Plain text. Environment.submit validates the declared type.
                arguments[key] = value
                cursor = parameter.end()
            calls.append((name, arguments))
            pos = match.end()

        return calls


class Qwen3p5Protocol(_NestedTagProtocol):
    chat_template = templates.get_template("qwen3p5.jinja")


class Qwen3p6Protocol(_NestedTagProtocol):
    chat_template = templates.get_template("qwen3p6.jinja")


class Qwen3p8Protocol(_NestedTagProtocol):
    chat_template = templates.get_template("qwen3p8.jinja")
