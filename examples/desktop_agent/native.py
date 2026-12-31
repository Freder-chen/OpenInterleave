"""Select a macOS window, capture it and send real mouse and keyboard input."""

import asyncio
import os
from concurrent.futures import Future
from dataclasses import dataclass

import AppKit as A
import ApplicationServices as AX
import objc
import Quartz as CG
import ScreenCaptureKit as SC

from openinterleave import ToolError

from . import tools

# AX windows can have identical titles and bounds. Match the WindowServer ID.
_AXUIElementGetWindow = None
objc.loadBundleFunctions(
    None, globals(), [("_AXUIElementGetWindow", b"i^{__AXUIElement=}o^I")], skip_undefined=True
)


def missing_permissions():
    missing = []
    if not AX.AXIsProcessTrusted() or not CG.CGPreflightPostEventAccess():
        missing.append("Accessibility")
    if not CG.CGPreflightScreenCaptureAccess():
        missing.append("Screen Recording")
    return ", ".join(missing)


def request_permissions():
    if not CG.CGPreflightScreenCaptureAccess():
        CG.CGRequestScreenCaptureAccess()
        page = "ScreenCapture"
    else:
        AX.AXIsProcessTrustedWithOptions({AX.kAXTrustedCheckOptionPrompt: True})
        page = "Accessibility"
    url = A.NSURL.URLWithString_(
        "x-apple.systempreferences:com.apple.preference.security?Privacy_" + page
    )
    A.NSWorkspace.sharedWorkspace().openURL_(url)


async def _request(method, *args, error):
    """AppKit and ScreenCaptureKit can complete on a different thread."""
    future = Future()

    def done(value, failure):
        if not future.set_running_or_notify_cancel():
            return
        if failure or value is None:
            future.set_exception(ToolError(error))
        else:
            future.set_result(value)

    method(*args, done)
    return await asyncio.wrap_future(future)


def list_windows(app="", *, pid=None):
    """Return visible windows in front-to-back order, omitting the agent panel."""
    query = app.strip().casefold().removesuffix(".app")
    windows = {}
    options = CG.kCGWindowListOptionOnScreenOnly | CG.kCGWindowListExcludeDesktopElements
    for item in CG.CGWindowListCopyWindowInfo(options, 0) or ():
        owner = item[CG.kCGWindowOwnerPID]
        if owner == os.getpid() or (pid is not None and pid != owner):
            continue
        if item[CG.kCGWindowLayer] != 0 or not item[CG.kCGWindowAlpha]:
            continue
        label = str(item.get(CG.kCGWindowOwnerName, "App"))
        if query and query not in label.casefold():
            continue
        if (query or pid) and (title := item.get(CG.kCGWindowName)):
            label += " · " + " ".join(title.split())[:120]
        wid = int(item[CG.kCGWindowNumber])
        windows[wid] = (f"{label} (#{wid})", {"pid": int(owner), "window_id": wid})
    return windows


async def launch_app(name):
    workspace = A.NSWorkspace.sharedWorkspace()
    url = workspace.URLForApplicationWithBundleIdentifier_(name)
    if not url:
        path = workspace.fullPathForApplication_(name)
        if not path:
            raise ToolError("App not found. Use its installed name or bundle ID.")
        url = A.NSURL.fileURLWithPath_(path)
    # Only select_window brings the app forward.
    config = A.NSWorkspaceOpenConfiguration.configuration()
    config.setActivates_(False)
    app = await _request(
        workspace.openApplicationAtURL_configuration_completionHandler_,
        url,
        config,
        error="Could not open the application.",
    )
    # Launch completion can precede the first window.
    for _ in range(30):
        if windows := list_windows(pid=app.processIdentifier()):
            return next(iter(windows.values()))
        await asyncio.sleep(0.1)
    return None


def _attribute(element, name):
    if element is not None:
        error, value = AX.AXUIElementCopyAttributeValue(element, name, None)
        if not error:
            return value


def _focused(window):
    # Window stacking order does not identify the keyboard recipient.
    if not _AXUIElementGetWindow:
        raise ToolError("Cannot verify the active window on this system.")
    app = _attribute(AX.AXUIElementCreateSystemWide(), "AXFocusedApplication")
    if not app or AX.AXUIElementGetPid(app, None) != (0, window["pid"]):
        return False
    focused = _attribute(app, "AXFocusedWindow")
    return focused is not None and _AXUIElementGetWindow(focused, None) == (0, window["window_id"])


async def select_window(window, check_stop):
    if _focused(window):
        return
    app = A.NSRunningApplication.runningApplicationWithProcessIdentifier_(window["pid"])
    check_stop()
    if not app or not app.activateWithOptions_(0):
        raise ToolError("Cannot activate the app. Refresh the window list.")
    target = AX.AXUIElementCreateApplication(window["pid"])
    for item in _attribute(target, "AXWindows") or ():
        if _AXUIElementGetWindow(item, None) == (0, window["window_id"]):
            check_stop()
            AX.AXUIElementPerformAction(item, "AXRaise")
            break
    for _ in range(20):
        await asyncio.sleep(0.05)
        if _focused(window):
            return
    raise ToolError("The requested window did not become active. Check list_windows.")


@dataclass
class Frame:
    width: int
    height: int
    image: str
    bounds: tuple
    focus: object | None

    def point(self, x, y):
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ToolError("Use coordinates inside the screenshot.")
        left, top, width, height = self.bounds
        return left + x * width / self.width, top + y * height / self.height


async def capture(window):
    """Capture the selected window alone, without the panel or a drop shadow."""
    content = await _request(
        SC.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_,
        True,
        True,
        error="Cannot list windows. Check Screen Recording access.",
    )
    for item in content.windows():
        if item.windowID() == window["window_id"]:
            break
    else:
        return None
    if not item.owningApplication() or item.owningApplication().processID() != window["pid"]:
        return None

    source = SC.SCContentFilter.alloc().initWithDesktopIndependentWindow_(item)
    (x, y), (width, height) = item.frame()
    scale = min(source.pointPixelScale(), 1600 / max(width, height))
    config = SC.SCStreamConfiguration.alloc().init()
    config.setWidth_(max(1, round(width * scale)))
    config.setHeight_(max(1, round(height * scale)))
    config.setIgnoreShadowsSingleWindow_(True)
    config.setShowsCursor_(False)
    focus = _attribute(AX.AXUIElementCreateApplication(window["pid"]), "AXFocusedUIElement")
    image = await _request(
        SC.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_,
        source,
        config,
        error="Cannot capture this window. Check Screen Recording access.",
    )
    # Release temporary JPEG buffers after each screenshot.
    with objc.autorelease_pool():
        bitmap = A.NSBitmapImageRep.alloc().initWithCGImage_(image)
        data = bitmap.representationUsingType_properties_(
            A.NSBitmapImageFileTypeJPEG, {A.NSImageCompressionFactor: 0.86}
        )
        if not data:
            raise ToolError("Cannot encode the window screenshot.")
        return Frame(
            bitmap.pixelsWide(),
            bitmap.pixelsHigh(),
            "data:image/jpeg;base64," + data.base64EncodedStringWithOptions_(0),
            (x, y, width, height),
            focus,
        )


# macOS virtual key codes. Literal text goes through Unicode events.
# fmt: off
_KEYS = {
    "a": 0, "f": 3, "g": 5, "z": 6, "return": 36, "l": 37, "tab": 48, "space": 49,
    "delete": 51, "escape": 53, "home": 115, "pageup": 116, "end": 119, "pagedown": 121,
    "left": 123, "right": 124, "down": 125, "up": 126,
}
# fmt: on
_BUTTONS = {
    "left": (CG.kCGMouseButtonLeft, CG.kCGEventLeftMouseDown, CG.kCGEventLeftMouseUp),
    "right": (CG.kCGMouseButtonRight, CG.kCGEventRightMouseDown, CG.kCGEventRightMouseUp),
    "middle": (CG.kCGMouseButtonCenter, CG.kCGEventOtherMouseDown, CG.kCGEventOtherMouseUp),
}


def _key(key="", *, text=""):
    *modifiers, key = key.split("+")
    flags = CG.kCGEventFlagMaskCommand if "cmd" in modifiers else 0
    if "shift" in modifiers:
        flags |= CG.kCGEventFlagMaskShift
    for down in (True, False):
        event = CG.CGEventCreateKeyboardEvent(None, 0 if text else _KEYS[key], down)
        CG.CGEventSetFlags(event, flags)
        if text:
            CG.CGEventKeyboardSetUnicodeString(event, len(text.encode("utf-16-le")) // 2, text)
        CG.CGEventPost(CG.kCGHIDEventTap, event)


def _mouse(kind, point, button=0, count=1):
    event = CG.CGEventCreateMouseEvent(None, kind, point, button)
    CG.CGEventSetIntegerValueField(event, CG.kCGMouseEventClickState, count)
    CG.CGEventSetFlags(event, 0)
    CG.CGEventPost(CG.kCGHIDEventTap, event)


async def perform(window, frame, name, args, check_stop):
    """Use the live desktop. Never refocus a window to replay a stale action."""
    if not _focused(window):
        raise ToolError("The active window changed. Select the target again.")

    if name in (tools.TypeText.name, tools.PressKey.name):
        app = AX.AXUIElementCreateApplication(window["pid"])
        focus = _attribute(app, "AXFocusedUIElement")
        if focus != frame.focus or (name == tools.TypeText.name and focus is None):
            raise ToolError("Input focus changed. Check the latest screenshot.")
        if _attribute(focus, "AXSubrole") == "AXSecureTextField":
            raise ToolError("Cannot type into a protected field.")
        if name == tools.PressKey.name:
            check_stop()
            _key(args["key"])
            return
        text = args["text"]
        for start in range(0, len(text), 8):
            if start:
                await asyncio.sleep(0.02)
                if not _focused(window) or _attribute(app, "AXFocusedUIElement") != focus:
                    raise ToolError("Input focus changed. Check the field for partial text.")
            check_stop()
            _key(text=text[start : start + 8])
        return

    if name == tools.Drag.name:
        point = frame.point(args["from_x"], args["from_y"])
        end = frame.point(args["to_x"], args["to_y"])
    elif name in (tools.Click.name, tools.Hover.name, tools.Scroll.name):
        point = frame.point(args["x"], args["y"])
        end = None
    else:
        raise ToolError("Unsupported mouse action.")
    info = CG.CGWindowListCopyWindowInfo(CG.kCGWindowListOptionIncludingWindow, window["window_id"])
    if (
        not info
        or tuple(info[0][CG.kCGWindowBounds][k] for k in ("X", "Y", "Width", "Height"))
        != frame.bounds
    ):
        raise ToolError("The window moved or resized. Check the new screenshot.")
    screen_height = CG.CGDisplayBounds(CG.CGMainDisplayID()).size.height
    for x, y in (point, end) if end is not None else (point,):
        if (
            A.NSWindow.windowNumberAtPoint_belowWindowWithWindowNumber_((x, screen_height - y), 0)
            != window["window_id"]
        ):
            raise ToolError("The target is covered or off screen.")

    check_stop()
    _mouse(CG.kCGEventMouseMoved, point)
    if name == tools.Hover.name:
        return
    if name == tools.Scroll.name:
        amount = min(args.get("amount", 3), 50)
        dx, dy = {
            "up": (0, amount),
            "down": (0, -amount),
            "left": (amount, 0),
            "right": (-amount, 0),
        }[args["direction"]]
        event = CG.CGEventCreateScrollWheelEvent(None, CG.kCGScrollEventUnitLine, 2, dy, dx)
        CG.CGEventSetLocation(event, point)
        CG.CGEventPost(CG.kCGHIDEventTap, event)
        return

    button, down, up = _BUTTONS[args.get("button", "left")]
    for count in range(1, args.get("count", 1) + 1):
        if count > 1 and not _focused(window):
            raise ToolError("The active window changed after the first click.")
        check_stop()
        _mouse(down, point, button, count)
        try:
            if end is not None:
                x, y = point
                for i in range(1, 19):
                    await asyncio.sleep(1 / 60)
                    if not _focused(window):
                        raise ToolError("The active window changed during the drag.")
                    check_stop()
                    point = x + (end[0] - x) * i / 18, y + (end[1] - y) * i / 18
                    _mouse(CG.kCGEventLeftMouseDragged, point)
            else:
                await asyncio.sleep(0.025)
        finally:
            _mouse(up, point, button, count)
