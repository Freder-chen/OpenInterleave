"""Tools for a single macOS desktop."""

import json
from dataclasses import dataclass

from openinterleave import Tool

from . import native
from .actions import Desktop

INTEGER = {"type": "integer"}
STRING = {"type": "string"}
POINT = {"x": INTEGER, "y": INTEGER}


@dataclass
class GetMousePosition(Tool):
    desktop: Desktop
    name = "get_mouse_position"
    description = "Get the pointer's global coordinates."
    read_only = True

    async def call(self, arguments, context=None):
        async with self.desktop.operation(self, arguments):
            return json.dumps(native.get_mouse_position())


@dataclass
class DescribeScreen(Tool):
    desktop: Desktop
    name = "describe_screen"
    description = "Answer a question about all screens."
    parameters = Tool.params({"question": STRING})
    read_only = True

    async def call(self, arguments, context=None):
        async with self.desktop.operation(self, arguments):
            result = await self.desktop.observe(arguments["question"])
            return json.dumps(result, ensure_ascii=False)


@dataclass
class LocateElement(Tool):
    # Locating may move the panel and authorize a subsequent click.
    desktop: Desktop
    name = "locate_element"
    description = "Find one visible target and return its global coordinates before clicking."
    parameters = Tool.params({"target": STRING})

    async def call(self, arguments, context=None):
        async with self.desktop.operation(self, arguments):
            result = await self.desktop.observe(arguments["target"], locate=True)
            return json.dumps(result, ensure_ascii=False)


@dataclass
class ListWindows(Tool):
    desktop: Desktop
    name = "list_windows"
    description = "List visible windows and their IDs."
    read_only = True

    async def call(self, arguments, context=None):
        async with self.desktop.operation(self, arguments):
            windows = native.list_windows()
            self.desktop.observed_windows = {w["window_id"]: w for w in windows}
            return json.dumps(windows, ensure_ascii=False)


@dataclass
class GetActiveWindow(Tool):
    desktop: Desktop
    name = "get_active_window"
    description = "Get the active window."
    read_only = True

    async def call(self, arguments, context=None):
        async with self.desktop.operation(self, arguments):
            return json.dumps(native.get_active_window(), ensure_ascii=False)


@dataclass
class OpenApp(Tool):
    desktop: Desktop
    name = "open_app"
    description = "Open an app by display name, file name or bundle ID."
    parameters = Tool.params({"name": STRING})

    async def call(self, arguments, context=None):
        return await self.desktop.act(self, arguments)


@dataclass
class FocusWindow(Tool):
    desktop: Desktop
    name = "focus_window"
    description = "Switch to a window from list_windows."
    parameters = Tool.params({"window_id": INTEGER})

    async def call(self, arguments, context=None):
        return await self.desktop.act(self, arguments)


@dataclass
class MouseMove(Tool):
    desktop: Desktop
    name = "mouse_move"
    description = "Move the pointer to global coordinates."
    parameters = Tool.params(POINT)

    async def call(self, arguments, context=None):
        return await self.desktop.act(self, arguments)


@dataclass
class MouseClick(Tool):
    desktop: Desktop
    name = "mouse_click"
    description = "Use the exact coordinates from locate_element. Defaults to one left click."
    parameters = Tool.params(
        POINT, button={**STRING, "enum": ["left", "right"]}, count={**INTEGER, "enum": [1, 2]}
    )

    async def call(self, arguments, context=None):
        return await self.desktop.act(self, arguments)


@dataclass
class MouseDrag(Tool):
    desktop: Desktop
    name = "mouse_drag"
    description = "Locate both endpoints, then drag from the first to the second."
    parameters = Tool.params({"x1": INTEGER, "y1": INTEGER, "x2": INTEGER, "y2": INTEGER})

    async def call(self, arguments, context=None):
        return await self.desktop.act(self, arguments)


@dataclass
class MouseScroll(Tool):
    desktop: Desktop
    name = "mouse_scroll"
    description = "Scroll in pixels at the pointer. Negative dy moves down, negative dx right."
    parameters = Tool.params({"dx": INTEGER, "dy": INTEGER})

    async def call(self, arguments, context=None):
        return await self.desktop.act(self, arguments)


@dataclass
class TypeText(Tool):
    desktop: Desktop
    name = "type_text"
    description = "Type one line in the focused field without pressing Enter."
    parameters = Tool.params({"text": STRING})

    async def call(self, arguments, context=None):
        return await self.desktop.act(self, arguments)


@dataclass
class PressKey(Tool):
    desktop: Desktop
    name = "press_key"
    description = "Press one key, such as enter, tab, escape or left."
    parameters = Tool.params({"key": STRING})

    async def call(self, arguments, context=None):
        return await self.desktop.act(self, arguments)


@dataclass
class Hotkey(Tool):
    desktop: Desktop
    name = "hotkey"
    description = 'Press a shortcut like ["cmd", "l"]. Use cmd, ctrl, alt or shift as modifiers.'
    parameters = Tool.params({"keys": {"type": "array", "items": STRING}})

    async def call(self, arguments, context=None):
        return await self.desktop.act(self, arguments)
