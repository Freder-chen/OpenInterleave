"""Discover macOS windows and operate one without bringing it forward."""

import asyncio
import json
import os
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from uuid import uuid4

import AppKit
import ApplicationServices as AX
import objc
import Quartz as CG
from cua_driver import (
    ActionDeliveryMode,
    ActionEffect,
    ActionRoute,
    CuaDriver,
    DriverError,
    DriverExecutionMode,
)

from openinterleave import ToolError

# AX windows can share the same bounds and title. Match the actual window ID.
_AXUIElementGetWindow = None
objc.loadBundleFunctions(
    None, globals(), [("_AXUIElementGetWindow", b"i^{__AXUIElement=}o^I")], skip_undefined=True
)


def missing_permissions():
    # CuaDriver.app captures windows. The panel uses Accessibility to check focus.
    return "" if AX.AXIsProcessTrusted() else "Accessibility"


def request_permissions():
    AX.AXIsProcessTrustedWithOptions({AX.kAXTrustedCheckOptionPrompt: True})
    url = AppKit.NSURL.URLWithString_(
        "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
    )
    AppKit.NSWorkspace.sharedWorkspace().openURL_(url)


@asynccontextmanager
async def driver_session():
    """Share CuaDriver.app, but give each conversation its own cursor."""
    driver = await asyncio.to_thread(CuaDriver.create)
    if driver.execution_mode() != DriverExecutionMode.DAEMON:
        await driver.shutdown()
        raise ToolError("Install and start CuaDriver.app to use the agent cursor.")
    session = f"OpenInterleave-{uuid4().hex[:6]}"

    async def call(tool, args):
        return await driver.call_tool(tool, json.dumps(dict(args, session=session)))

    try:
        await _data(call, "start_session", {})
        await _data(call, "set_agent_cursor", {"enabled": True})
        yield call
    finally:
        # Stop can arrive after the daemon starts a session but before it replies.
        with suppress(DriverError):
            await call("end_session", {})


async def _data(call, tool, request):
    try:
        result = await call(tool, request)
    except DriverError as error:
        if tool == "start_session":
            raise ToolError("Check CuaDriver.app and run cua-driver permissions grant.") from error
        raise ToolError(f"{tool} failed. Check the target and permissions.") from error
    if result.is_error:
        raise ToolError(f"{tool} failed ({result.error_code or 'unavailable'}).")
    return json.loads(result.structured_json or "{}"), result.images


async def app_windows(call, tool, args):
    """Use the driver's background launch and return only selectable windows."""
    if tool == "launch_app":
        request = {"name": args["name"].strip()}
    else:
        request = {"on_screen_only": True}
        if app := args.get("app", "").strip():
            request["app"] = app
    data, _ = await _data(call, tool, request)
    if data.get("self_activation_suppressed") is False:
        return None

    windows = {}
    for item in data.get("windows") or ():
        pid, wid = item.get("pid"), item.get("window_id")
        if (
            not pid
            or not wid
            or pid == os.getpid()
            or item.get("kind") in ("window_sharing_indicator", "passive_popup")
            or item.get("minimized")
            or item.get("on_current_space") is False
            or item.get("is_on_screen") is False
        ):
            continue
        label = item.get("app_name") or data.get("name") or "App"
        if ("app" in request or "name" in request) and item.get("title"):
            label += " · " + " ".join(item["title"].split())[:120]
        windows[wid] = (f"{label} (#{wid})", {"pid": pid, "window_id": wid})
    return windows


def _attribute(element, name):
    if element is not None:
        error, value = AX.AXUIElementCopyAttributeValue(element, name, None)
        if not error:
            return value


def _button_at(state, frame, x, y):
    """Match screenshot pixels to a single button in the current accessibility tree."""
    if state.get("truncated") or state.get("degraded"):
        return None
    x = frame.bounds["x"] + x * frame.bounds["width"] / frame.width
    y = frame.bounds["y"] + y * frame.bounds["height"] / frame.height
    matches = []
    for item in state.get("elements") or ():
        box = item.get("frame")
        if (
            box
            and item["role"] == "AXButton"
            and item.get("enabled")
            and "AXPress" in (item.get("actions") or ())
            and box["x"] <= x < box["x"] + box["w"]
            and box["y"] <= y < box["y"] + box["h"]
        ):
            matches.append(item.get("element_token"))
    return matches[0] if len(matches) == 1 else None


@dataclass
class Frame:
    width: int
    height: int
    capture_id: str
    image: str
    bounds: dict
    revision: int
    focus: object
    selection: object

    def check_target(self, window, state, name, args):
        """Reject stale actions and resolve buttons that can be pressed without moving focus."""
        # Resizing a window can leave the accessibility tree revision unchanged.
        info = CG.CGWindowListCopyWindowInfo(
            CG.kCGWindowListOptionIncludingWindow, window["window_id"]
        )
        if (
            not info
            or info[0][CG.kCGWindowOwnerPID] != window["pid"]
            or state["ui_tree_revision"] != self.revision
            or any(info[0][CG.kCGWindowBounds][k.capitalize()] != v for k, v in self.bounds.items())
        ):
            raise ToolError("The window changed. Check the new screenshot.")
        if name in ("hover", "scroll"):
            return

        pointer = name in ("click", "drag")
        app = AX.AXUIElementCreateApplication(window["pid"])
        foreground = _attribute(app, "AXFrontmost")
        if foreground is None:
            raise ToolError("Cannot verify whether the target app is active.")
        if pointer and not foreground:
            return
        focus = _attribute(app, "AXFocusedUIElement")
        if focus is None or _attribute(focus, "AXSubrole") == "AXSecureTextField":
            raise ToolError("Input focus is unavailable or protected.")
        if focus != self.focus or _attribute(focus, "AXSelectedTextRange") != self.selection:
            raise ToolError("Focus or selection changed. Check the new screenshot.")

        # A pixel click can make another window of the same app the key window.
        if not foreground:
            return
        if name == "click" and args.get("button", "left") == "left" and args.get("count", 1) == 1:
            if button := _button_at(state, self, args["x"], args["y"]):
                return button
        focused = _attribute(app, "AXFocusedWindow")
        if (
            focused is None
            or _AXUIElementGetWindow is None
            or _AXUIElementGetWindow(focused, None) != (0, window["window_id"])
        ):
            raise ToolError("Cannot confirm that the selected window has keyboard focus.")
        # A zero-length selection is still an insertion point.
        if self.selection is not None and (pointer or args.get("key") == "tab"):
            raise ToolError(
                "This action could move the text caret or change the selection. "
                "Ask the user to leave the text field. The window can stay in front."
            )


async def _window_state(call, window, *, screenshot):
    request = dict(
        window,
        include_accessibility_tree=True,
        include_screenshot=screenshot,
        tree_format="elements",
        max_image_dimension=1600,
    )
    state, images = await _data(call, "get_window_state", request)
    if state.get("ui_tree_revision") is None or any(state.get(k) != v for k, v in window.items()):
        raise ToolError("Selected window unavailable. Check permissions or reselect it.")
    return state, images


async def capture(call, window):
    state, images = await _window_state(call, window, screenshot=True)
    if (
        len(images) != 1
        or not state.get("screenshot_frame_valid")
        or not state.get("capture_id")
        or not state.get("window_bounds")
    ):
        raise ToolError("Cannot capture the selected window.")
    image = images[0]
    app = AX.AXUIElementCreateApplication(window["pid"])
    focus = _attribute(app, "AXFocusedUIElement")
    return Frame(
        state["screenshot_width"],
        state["screenshot_height"],
        state["capture_id"],
        f"data:{image.mime_type};base64,{image.data_base64}",
        state["window_bounds"],
        state["ui_tree_revision"],
        focus,
        _attribute(focus, "AXSelectedTextRange"),
    )


async def perform(call, window, frame, name, args, check):
    """Recheck the target after inference. Never retry a rejected action in the foreground."""
    for prefix in ("", "from_", "to_"):
        if prefix + "x" in args:
            x, y = args[prefix + "x"], args[prefix + "y"]
            if not (0 <= x < frame.width and 0 <= y < frame.height):
                raise ToolError("Use coordinates inside the window screenshot.")

    state, _ = await _window_state(call, window, screenshot=False)
    button = frame.check_target(window, state, name, args)
    if button:
        args = dict(element_token=button, action="press")
    elif name == "click":
        args = dict(args, capture_id=frame.capture_id)
    elif name == "type_text":
        args = dict(args, literal=True)
    request = dict(args, target=dict(kind="window", **window), delivery_mode="background")
    if name != "hover":
        request["ui_tree_revision"] = frame.revision
    check()
    result = await call(name, request)
    action = result.action
    if result.is_error or (action and action.effect == ActionEffect.REFUSED):
        raise ToolError(f"Background action refused ({result.error_code or name}). Do not retry.")
    if (
        not action
        or (button and action.route != ActionRoute.ACCESSIBILITY)
        or action.route == ActionRoute.GLOBAL_INPUT
        or (action.delivery and action.delivery.mode == ActionDeliveryMode.FOREGROUND)
    ):
        raise RuntimeError("Unexpected input delivery")
    return action.effect.name.lower()
