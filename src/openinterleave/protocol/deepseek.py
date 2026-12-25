"""DeepSeek-V4 with preserved reasoning and DSML function calls."""

# ruff: noqa: RUF001
# V4 control tokens require fullwidth vertical bars.
import json
import re

from .base import ModelProtocol

_EOS = "<｜end▁of▁sentence｜>"
_USER = "<｜User｜>"
_ASSISTANT = "<｜Assistant｜>"
_CALLS = "<｜DSML｜tool_calls>"
_END_CALLS = "</｜DSML｜tool_calls>"
_INVOKE = re.compile(r'<｜DSML｜invoke name="([^"]+)">(.*?)</｜DSML｜invoke>\s*', re.S)
_PARAMETER = re.compile(
    r'<｜DSML｜parameter name="([^"]+)" string="(true|false)">(.*?)</｜DSML｜parameter>\s*', re.S
)


def _elements(pattern, body):
    """Consume every element. A broken sibling invalidates the whole call list."""
    pos = 0
    while pos < len(body):
        match = pattern.match(body, pos)
        if not match:
            raise ValueError("Malformed DSML element")
        yield match.groups()
        pos = match.end()


class DeepSeekProtocol(ModelProtocol):
    """Preserve V4 reasoning and append native user and tool-result blocks."""

    async def _load_tokens(self, backend):
        thinking = "<think>" if self.thinking else "</think>"
        ids = await backend.tokenize(_EOS + _USER + _ASSISTANT + thinking)
        eos, self._user, self._assistant, think = ids
        self.assistant_header = [self._assistant, think]
        self.stop_ids = {eos}
        self._turn_end = [eos]

    def _content(self, event):
        # Prevent external content from introducing V4 role or tool boundaries.
        text = re.sub(r"<(?=｜|/?(?:think|tool_result)>)", "\uff1c", event.text)
        return text.replace("｜DSML｜", "∣DSML∣")

    def _suffix(self, history, events):
        prefix = ""
        marker = _USER
        if history[-1] not in self.stop_ids:
            last = next((t for t in reversed(history) if t in (self._user, self._assistant)), None)
            if last == self._user:
                marker = "\n\n"
            elif last == self._assistant:
                prefix = _EOS
        parts = []
        for event in events:
            text = self._content(event)
            parts.append(f"<tool_result>{text}</tool_result>" if event.role == "tool" else text)
        return prefix + marker + "\n\n".join(parts)

    def visible_text(self, text):
        # The opening <think> belongs to the V4 header, outside the sampled text.
        text = text.removesuffix(_EOS)
        if self.thinking:
            _, end, text = text.partition("</think>")
            if not end:
                return None
        if "<think>" in text or "</think>" in text:
            return None
        return text.strip()

    def _calls(self, text):
        """Read a complete DSML block after optional visible assistant text."""
        if "｜DSML｜" not in text:
            return []
        content, opening, body = text.partition(_CALLS)
        if not opening or "｜DSML｜" in content or not body.endswith(_END_CALLS):
            raise ValueError("Incomplete DSML tool calls")
        calls = []
        for name, params in _elements(_INVOKE, body.removesuffix(_END_CALLS).strip()):
            arguments = {}
            for key, string, value in _elements(_PARAMETER, params.strip()):
                if key in arguments or "｜DSML｜" in value:
                    raise ValueError("Invalid DSML parameter")
                arguments[key] = value if string == "true" else json.loads(value)
            calls.append((name, arguments))
        if not calls:
            raise ValueError("Empty DSML tool calls")
        return calls
