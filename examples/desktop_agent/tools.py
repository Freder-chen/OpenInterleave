"""Tools for a single macOS desktop."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from openinterleave import Tool

from . import native

if TYPE_CHECKING:
    from .environment import DesktopEnvironment

INTEGER = {"type": "integer"}
STRING = {"type": "string"}
POINT = {"x": INTEGER, "y": INTEGER}


@dataclass
class GetMousePosition(Tool):
    env: DesktopEnvironment
    name = "get_mouse_position"
    description = "Get the pointer's global coordinates."
    read_only = True

    async def call(self, arguments):
        async with self.env.operation(self, arguments):
            return json.dumps(native.get_mouse_position())


@dataclass
class DescribeScreen(Tool):
    env: DesktopEnvironment
    name = "describe_screen"
    description = "Answer a question about all screens."
    parameters = Tool.params({"question": STRING})
    read_only = True

    async def call(self, arguments):
        async with self.env.operation(self, arguments):
            result = await self.env.inspect_screen(arguments["question"])
            return json.dumps(result, ensure_ascii=False)


@dataclass
class LocateElement(Tool):
    # Locating may move the panel and authorize a subsequent click.
    env: DesktopEnvironment
    name = "locate_element"
    description = "Find one visible target and return its global coordinates before clicking."
    parameters = Tool.params({"target": STRING})

    async def call(self, arguments):
        async with self.env.operation(self, arguments):
            result = await self.env.inspect_screen(arguments["target"], locate=True)
            return json.dumps(result, ensure_ascii=False)


@dataclass
class ListWindows(Tool):
    env: DesktopEnvironment
    name = "list_windows"
    description = "List visible windows and their IDs."
    read_only = True

    async def call(self, arguments):
        async with self.env.operation(self, arguments):
            windows = native.list_windows()
            self.env.observed_windows = {w["window_id"]: w for w in windows}
            return json.dumps(windows, ensure_ascii=False)


@dataclass
class GetActiveWindow(Tool):
    env: DesktopEnvironment
    name = "get_active_window"
    description = "Get the active window."
    read_only = True

    async def call(self, arguments):
        async with self.env.operation(self, arguments):
            return json.dumps(native.get_active_window(), ensure_ascii=False)


@dataclass
class OpenApp(Tool):
    env: DesktopEnvironment
    name = "open_app"
    description = "Open an app by display name, file name or bundle ID."
    parameters = Tool.params({"name": STRING})

    async def call(self, arguments):
        return await self.env.act(self, arguments)


@dataclass
class FocusWindow(Tool):
    env: DesktopEnvironment
    name = "focus_window"
    description = "Switch to a window from list_windows."
    parameters = Tool.params({"window_id": INTEGER})

    async def call(self, arguments):
        return await self.env.act(self, arguments)


@dataclass
class MouseMove(Tool):
    env: DesktopEnvironment
    name = "mouse_move"
    description = "Move the pointer to global coordinates."
    parameters = Tool.params(POINT)

    async def call(self, arguments):
        return await self.env.act(self, arguments)


@dataclass
class MouseClick(Tool):
    env: DesktopEnvironment
    name = "mouse_click"
    description = "Use the exact coordinates from locate_element. Defaults to one left click."
    parameters = Tool.params(
        POINT, button={**STRING, "enum": ["left", "right"]}, count={**INTEGER, "enum": [1, 2]}
    )

    async def call(self, arguments):
        return await self.env.act(self, arguments)


@dataclass
class MouseDrag(Tool):
    env: DesktopEnvironment
    name = "mouse_drag"
    description = "Locate both endpoints, then drag from the first to the second."
    parameters = Tool.params({"x1": INTEGER, "y1": INTEGER, "x2": INTEGER, "y2": INTEGER})

    async def call(self, arguments):
        return await self.env.act(self, arguments)


@dataclass
class MouseScroll(Tool):
    env: DesktopEnvironment
    name = "mouse_scroll"
    description = "Scroll in pixels at the pointer. Negative dy moves down, negative dx right."
    parameters = Tool.params({"dx": INTEGER, "dy": INTEGER})

    async def call(self, arguments):
        return await self.env.act(self, arguments)


@dataclass
class TypeText(Tool):
    env: DesktopEnvironment
    name = "type_text"
    description = "Type one line in the focused field without pressing Enter."
    parameters = Tool.params({"text": STRING})

    def validate_arguments(self, arguments):
        super().validate_arguments(arguments)
        native.validate_text(arguments["text"])

    async def call(self, arguments):
        return await self.env.act(self, arguments)


@dataclass
class PressKey(Tool):
    env: DesktopEnvironment
    name = "press_key"
    description = "Press one key, such as enter, tab, escape or left."
    parameters = Tool.params({"key": STRING})

    def validate_arguments(self, arguments):
        super().validate_arguments(arguments)
        native.parse_hotkey([arguments["key"]])

    async def call(self, arguments):
        return await self.env.act(self, arguments)


@dataclass
class Hotkey(Tool):
    env: DesktopEnvironment
    name = "hotkey"
    description = 'Press a shortcut like ["cmd", "l"]. Use cmd, ctrl, alt or shift as modifiers.'
    parameters = Tool.params({"keys": {"type": "array", "items": STRING}})

    def validate_arguments(self, arguments):
        super().validate_arguments(arguments)
        native.parse_hotkey(arguments["keys"])

    async def call(self, arguments):
        return await self.env.act(self, arguments)
