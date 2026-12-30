"""Window-local input tools. The panel owns the destination and delivery mode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from openinterleave import Tool

if TYPE_CHECKING:
    from .environment import DesktopEnvironment

INTEGER = {"type": "integer"}
POINT = {"x": INTEGER, "y": INTEGER}


@dataclass
class DesktopAction(Tool):
    env: DesktopEnvironment

    async def call(self, arguments):
        return await self.env.act(self.name, arguments)


class Click(DesktopAction):
    name = "click"
    description = "Click a screenshot pixel. Defaults to one left click."
    parameters = Tool.params(
        POINT,
        button={"type": "string", "enum": ["left", "right"]},
        count={**INTEGER, "enum": [1, 2]},
    )


class Hover(DesktopAction):
    name = "hover"
    description = "Hover over a screenshot pixel to reveal controls."
    parameters = Tool.params(POINT)


class Drag(DesktopAction):
    name = "drag"
    description = "Drag between two pixels in the same window."
    parameters = Tool.params({f"{end}_{axis}": INTEGER for end in ("from", "to") for axis in POINT})


class Scroll(DesktopAction):
    name = "scroll"
    description = "Scroll at a screenshot pixel by 1 to 50 wheel notches."
    parameters = Tool.params(
        {**POINT, "direction": {"type": "string", "enum": ["up", "down", "left", "right"]}},
        amount=INTEGER,
    )

    def validate_arguments(self, arguments):
        super().validate_arguments(arguments)
        if not 1 <= arguments.get("amount", 3) <= 50:
            raise ValueError("Expected 1 to 50 wheel notches")


class TypeText(DesktopAction):
    name = "type_text"
    description = "Insert one line in the selected window's focused field."
    parameters = Tool.params({"text": {"type": "string"}})

    def validate_arguments(self, arguments):
        super().validate_arguments(arguments)
        text = arguments["text"]
        if not text or any(
            ord(c) < 32 or 127 <= ord(c) <= 159 or c in "\u2028\u2029" for c in text
        ):
            raise ValueError("Use press_key for control characters")


class PressKey(DesktopAction):
    name = "press_key"
    description = "Press a navigation or editing key in the selected window."
    keys = "return escape tab space delete up down left right home end pageup pagedown cmd+a cmd+z"
    parameters = Tool.params({"key": {"type": "string", "enum": keys.split()}})
