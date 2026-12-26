"""A single desktop turn. Every side effect goes through the same target check."""

import asyncio
import json
import os
from functools import partial

import native
import vision

from openinterleave.tools import Tool

INTEGER = {"type": "integer"}
STRING = {"type": "string"}
POINT = {"x": INTEGER, "y": INTEGER}


def contains(bounds, x, y):
    return (
        bounds["x"] <= x < bounds["x"] + bounds["width"]
        and bounds["y"] <= y < bounds["y"] + bounds["height"]
    )


class Desktop:
    def __init__(self, backend, ui):
        self.backend = backend
        self.ui = ui
        self.layout = []
        self.window = {}
        self.focus = {}
        self.locations = {}
        self.observed_windows = {}
        self.last_action = ""
        self.revision = 0
        self.observed_revision = -1
        self.initial_observation = None

    def tools(self):
        def bind(name, description, properties=None, optional=()):
            fields = properties or {}
            parameters = {
                "type": "object",
                "properties": fields,
                "required": [field for field in fields if field not in optional],
            }
            schema = {"name": name, "description": description, "parameters": parameters}
            return Tool(schema, partial(self.call, name))

        return [
            bind("get_mouse_position", "Get the pointer's global coordinates."),
            bind("describe_screen", "Answer a question about all screens.", {"question": STRING}),
            bind(
                "locate_element",
                "Find one visible target and return its global coordinates before clicking.",
                {"target": STRING},
            ),
            bind("list_windows", "List visible windows and their IDs."),
            bind("get_active_window", "Get the active window."),
            bind(
                "open_app", "Open an app by display name, file name or bundle ID.", {"name": STRING}
            ),
            bind("focus_window", "Switch to a window from list_windows.", {"window_id": INTEGER}),
            bind("mouse_move", "Move the pointer to global coordinates.", POINT),
            bind(
                "mouse_click",
                "Use the exact coordinates from locate_element. The default is one left click.",
                {
                    **POINT,
                    "button": {**STRING, "enum": ["left", "right"]},
                    "count": {**INTEGER, "enum": [1, 2]},
                },
                optional=("button", "count"),
            ),
            bind(
                "mouse_drag",
                "Use locate_element for both endpoints, then drag from the first to the second.",
                {"x1": INTEGER, "y1": INTEGER, "x2": INTEGER, "y2": INTEGER},
            ),
            bind(
                "mouse_scroll",
                "Scroll in pixels at the pointer. Negative dy moves down. Negative dx moves right.",
                {"dx": INTEGER, "dy": INTEGER},
            ),
            bind(
                "type_text",
                "Type one line in the focused field without pressing Enter.",
                {"text": STRING},
            ),
            bind(
                "press_key", "Press one key, such as enter, tab, escape or left.", {"key": STRING}
            ),
            bind(
                "hotkey",
                'Press a shortcut like ["cmd", "l"]. Use cmd, ctrl, alt or shift as modifiers.',
                {"keys": {"type": "array", "items": STRING}},
            ),
        ]

    async def observe(self, question, *, locate=False, after_action=False):
        status = "Sending all screens to the model"
        if locate:
            status += f" to find {question}"
        # Navigation can finish during the vision request. Only repeat the observation.
        for _ in range(2 if after_action else 1):
            self.ui.check()
            self.ui.update("status", status)
            revision = self.revision
            window = native.get_active_window()
            result = await vision.observe(self.backend, question, locate=locate)
            self.ui.check()
            point = None
            if locate and result.get("found"):
                point = (result["x"], result["y"])
                await self.ui.avoid((*point, 1, 1))
            # A slow vision request must not overwrite a more recent desktop state.
            if revision == self.revision and window == native.get_active_window():
                break
            status = "Desktop changed. Checking the result again..."
        else:
            raise RuntimeError("The desktop changed. Locate the target again.")
        if (
            revision != self.observed_revision
            or window != self.window
            or self.layout != result["displays"]
        ):
            self.locations.clear()
        self.observed_revision = revision
        self.layout = result["displays"]
        self.window = window
        self.focus = native.element_at() if self.ui.can_inspect() else {}
        if point and self.ui.can_inspect():
            self.locations[point] = (result, native.element_at(*point))
        return result

    async def call(self, action, **args):
        self.ui.check()
        self.ui.update("tool", f"{action}({json.dumps(args, ensure_ascii=False)})")
        try:
            if action == "get_mouse_position":
                return native.get_mouse_position()
            if action == "list_windows":
                windows = native.list_windows()
                self.observed_windows = {w["window_id"]: w for w in windows}
                return windows
            if action == "get_active_window":
                return native.get_active_window()
            if action == "describe_screen":
                return await self.observe(args["question"])
            if action == "locate_element":
                return await self.observe(args["target"], locate=True)
            return await self.act(action, args)
        except (RuntimeError, ValueError) as error:
            return {"error": str(error)}

    async def act(self, action, args):
        self.ui.check_control()
        if self.last_action and not self.layout:
            raise RuntimeError(
                "Check the last action with describe_screen or locate_element first."
            )
        points = []
        if action not in ("open_app", "focus_window") and not self.layout:
            if not self.initial_observation or self.initial_observation.done():
                self.initial_observation = asyncio.create_task(
                    self.observe(
                        "Describe the active window and focused control. Omit sensitive details."
                    )
                )
            await self.initial_observation
        # Keep the original target through panel moves and concurrent observations.
        layout, window, focus = self.layout, self.window, self.focus
        locations = self.locations.copy()
        expected = ""
        if action == "open_app":
            # Lookup errors are tool feedback. No application has been launched yet.
            expected = args["name"]
            args = {"path": await asyncio.to_thread(native.resolve_app, expected)}
        elif action == "focus_window":
            window_id = args["window_id"]
            current = next((w for w in native.list_windows() if w["window_id"] == window_id), None)
            if not current or current != self.observed_windows.get(window_id):
                raise RuntimeError("The window changed or was not listed. Call list_windows first.")
            expected = current["app"]
        elif action == "press_key":
            expected = args["key"]
        elif action in ("mouse_move", "mouse_click"):
            points = [(args["x"], args["y"])]
        elif action == "mouse_drag":
            points = [(args["x1"], args["y1"]), (args["x2"], args["y2"])]
        elif action == "mouse_scroll":
            if max(abs(args["dx"]), abs(args["dy"])) > 5000:
                raise ValueError("Scroll at most 5000 pixels at a time.")
            mouse = native.get_mouse_position()
            if "error" in mouse:
                return mouse
            points = [(mouse["x"], mouse["y"])]

        if points:
            if any(not any(contains(d, *p) for d in layout) for p in points):
                raise ValueError("The coordinates are off screen. Locate the target again.")
            xs, ys = zip(*points)
            rect = (min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1)
            await self.ui.avoid(rect)

        if action == "mouse_scroll":
            now = native.get_mouse_position()
            if (now.get("x"), now.get("y")) != points[0]:
                raise RuntimeError("The pointer moved. Check its position before scrolling.")

        if action not in ("open_app", "focus_window"):
            active = native.get_active_window()
            if window != active or vision.display_layout() != layout:
                raise RuntimeError(
                    "The active window or display layout changed. Check the screen again."
                )
            if points:
                elements = [native.element_at(*p) for p in points]
            else:
                elements = [native.element_at()]
                if (
                    not active
                    or not elements[0]
                    or elements[0]["pid"] != active["pid"]
                    or elements[0] != focus
                ):
                    raise RuntimeError(
                        "Cannot verify keyboard focus. Find and focus the target first."
                    )
            for element in elements:
                if (
                    element.get("pid") == os.getpid()
                    or element.get("subrole") == "AXSecureTextField"
                ):
                    raise RuntimeError("Cannot control the assistant panel or password fields.")
            if action in ("mouse_click", "mouse_drag"):
                for point, element in zip(points, elements, strict=True):
                    if not element.get("pid") or not element.get("role"):
                        raise RuntimeError("Cannot verify the control. Locate it again.")
                    saved = locations.get(point)
                    if not saved or saved[1] != element:
                        raise RuntimeError(
                            "Call locate_element again and use the exact coordinates it returns."
                        )

        self.ui.check_control()
        self.ui.update("status", "Running " + action)
        if points:
            display_id = next(d["display_id"] for d in layout if contains(d, *points[0]))
            expected = f"display {display_id}"
            if points[0] in locations:
                label = locations[points[0]][0].get("description")
                if label:
                    expected = f"{label} on {expected}"
        self.revision += 1
        try:
            await native.perform(action, args, self.ui.check)
        except Exception as error:  # noqa: BLE001 - never replay a partially executed action
            reason = (
                str(error)
                if isinstance(error, (RuntimeError, ValueError))
                else type(error).__name__
            )
            self.ui.stop(f"Stopped ({reason}). Check the result before continuing.")
            raise asyncio.CancelledError

        self.revision += 1
        completed = self.revision
        self.last_action = action
        await asyncio.sleep(0.35)
        try:
            result = await self.observe(
                f"After {action}, what changed for {expected or 'the active app'}? "
                "Check the target display. Negative origins mean screens on the left or above. "
                "Briefly describe the target and result. If unsure, say 'unverified'. "
                "Omit sensitive details.",
                after_action=True,
            )
        except Exception as error:  # noqa: BLE001 - the input has already been delivered
            self.ui.check()
            if completed == self.revision and self.observed_revision != completed:
                self.layout = []
                self.locations.clear()
            return {
                "performed": action,
                "observation": (
                    f"Action sent. Result unverified ({type(error).__name__}). "
                    "Check the screen before continuing. Do not repeat the action."
                ),
            }
        return {"performed": action, "observation": result["description"], "active": self.window}
