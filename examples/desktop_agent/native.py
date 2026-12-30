"""Capture and operate the exact macOS window selected in the panel."""

import json
import os
from dataclasses import dataclass

import AppKit
import ApplicationServices as AX
import objc
import Quartz as CG
from cua_driver import ActionDeliveryMode, ActionEffect, ActionRoute, DriverError

from openinterleave import ToolError

# AX windows can share the same bounds and title. Match the actual window ID.
_AXUIElementGetWindow = None
objc.loadBundleFunctions(
    None, globals(), [("_AXUIElementGetWindow", b"i^{__AXUIElement=}o^I")], skip_undefined=True
)


def missing_permissions():
    missing = []
    if not CG.CGPreflightScreenCaptureAccess():
        missing.append("Screen Recording")
    if not AX.AXIsProcessTrusted():
        missing.append("Accessibility")
    return ", ".join(missing)


def request_permissions():
    if not CG.CGPreflightScreenCaptureAccess():
        CG.CGRequestScreenCaptureAccess()
        page = "Privacy_ScreenCapture"
    elif not AX.AXIsProcessTrusted():
        AX.AXIsProcessTrustedWithOptions({AX.kAXTrustedCheckOptionPrompt: True})
        page = "Privacy_Accessibility"
    else:
        return
    url = AppKit.NSURL.URLWithString_(
        "x-apple.systempreferences:com.apple.preference.security?" + page
    )
    AppKit.NSWorkspace.sharedWorkspace().openURL_(url)


def list_windows():
    """Only the local picker sees other apps and window titles."""
    options = CG.kCGWindowListOptionOnScreenOnly | CG.kCGWindowListExcludeDesktopElements
    windows = []
    for info in CG.CGWindowListCopyWindowInfo(options, CG.kCGNullWindowID) or ():
        pid = int(info[CG.kCGWindowOwnerPID])
        if pid == os.getpid() or info[CG.kCGWindowLayer] != 0 or not info[CG.kCGWindowAlpha]:
            continue
        window_id = int(info[CG.kCGWindowNumber])
        app = info.get(CG.kCGWindowOwnerName, "App")
        title = info.get(CG.kCGWindowName) or "Untitled"
        windows.append((f"{app} · {title} (#{window_id})", {"pid": pid, "window_id": window_id}))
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
        front = _attribute(AX.AXUIElementCreateSystemWide(), "AXFocusedApplication")
        if front is None:
            raise ToolError("Cannot verify the foreground application.")
        app = AX.AXUIElementCreateApplication(window["pid"])
        foreground = front == app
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
        focused = _attribute(front, "AXFocusedWindow")
        if (
            focused is None
            or _AXUIElementGetWindow is None
            or _AXUIElementGetWindow(focused, None) != (0, window["window_id"])
        ):
            raise ToolError("Cannot confirm that the selected window has keyboard focus.")
        if self.selection is not None and (pointer or args.get("key") == "tab"):
            raise ToolError("This action could move focus out of the active field.")


async def _window_state(driver, window, *, screenshot):
    request = dict(
        window,
        include_accessibility_tree=True,
        include_screenshot=screenshot,
        tree_format="elements",
        max_image_dimension=1600,
    )
    try:
        result = await driver.call_tool("get_window_state", json.dumps(request))
    except DriverError as error:
        raise ToolError(
            "Cannot read the selected window. Check permissions or reselect it."
        ) from error
    state = json.loads(result.structured_json or "{}")
    if (
        result.is_error
        or state.get("ui_tree_revision") is None
        or any(state.get(k) != v for k, v in window.items())
    ):
        raise ToolError("Selected window unavailable. Check permissions or reselect it.")
    return state, result.images


async def capture(driver, window):
    state, images = await _window_state(driver, window, screenshot=True)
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


async def perform(driver, window, frame, name, args, check):
    """Recheck the target after inference. Never retry a rejected action in the foreground."""
    for prefix in ("", "from_", "to_"):
        if prefix + "x" in args:
            x, y = args[prefix + "x"], args[prefix + "y"]
            if not (0 <= x < frame.width and 0 <= y < frame.height):
                raise ToolError("Use coordinates inside the window screenshot.")

    state, _ = await _window_state(driver, window, screenshot=False)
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
    result = await driver.call_tool(name, json.dumps(request))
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
