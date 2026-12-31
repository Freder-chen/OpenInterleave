"""Select a macOS window and use the system mouse and keyboard."""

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


class ListWindows(DesktopAction):
    name = "list_windows"
    description = "List window IDs. Pass an app name to include its window titles."
    parameters = Tool.params({}, app={"type": "string"})


class LaunchApp(DesktopAction):
    name = "launch_app"
    description = "Open an app by name or bundle ID and select its front window."
    parameters = Tool.params({"name": {"type": "string"}})

    def validate_arguments(self, arguments):
        super().validate_arguments(arguments)
        name = arguments["name"].strip()
        if not name or not name.isprintable() or name.startswith("-") or "/" in name or ":" in name:
            raise ValueError("Use an application name, without a path or arguments")


class SelectWindow(DesktopAction):
    name = "select_window"
    description = "Bring a listed window to the front."
    parameters = Tool.params({"window_id": INTEGER})


class Screenshot(DesktopAction):
    name = "screenshot"
    description = "Capture the selected window and return a fresh image with its pixel dimensions."


class Click(DesktopAction):
    name = "click"
    description = "Click a screenshot pixel. Defaults to one left click."
    parameters = Tool.params(
        POINT,
        button={"type": "string", "enum": ["left", "right", "middle"]},
        count={**INTEGER, "enum": [1, 2, 3]},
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
        amount={**INTEGER, "exclusiveMinimum": 0, "maximum": 50},
    )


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
    keys = (
        "return escape tab shift+tab space delete up down left right home end pageup pagedown "
        "cmd+a cmd+z cmd+shift+z cmd+l cmd+f cmd+g cmd+shift+g cmd+left cmd+right cmd+up cmd+down"
    )
    parameters = Tool.params({"key": {"type": "string", "enum": keys.split()}})


# Register mouse and keyboard tools together. Each consumes one screenshot.
INPUT_TOOLS = (Click, Hover, Drag, Scroll, TypeText, PressKey)
