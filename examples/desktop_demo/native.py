"""Window inspection and interruptible input on the macOS desktop."""

import asyncio
import os
from pathlib import Path

import AppKit
import ApplicationServices as AX
import objc
import Quartz as CG
from CoreFoundation import CFEqual

SOURCE_TAG = 0x4F494E54  # Mark our own events so they cannot trigger the user's stop shortcut.


def get_mouse_position():
    event = CG.CGEventCreate(None)
    if event is None:
        return {"error": "No macOS desktop session is available."}
    point = CG.CGEventGetLocation(event)
    error, displays, count = CG.CGGetDisplaysWithPoint(point, 1, None, None)
    if error or not count:
        return {"error": "No active display under the mouse pointer."}

    bounds = CG.CGDisplayBounds(displays[0])
    return {
        "x": point.x,
        "y": point.y,
        "unit": "points",
        "display": {
            "x": int(bounds.origin.x),
            "y": int(bounds.origin.y),
            "width": int(bounds.size.width),
            "height": int(bounds.size.height),
        },
    }


def list_windows():
    """Visible application windows, front to back, in global Quartz points."""
    options = CG.kCGWindowListOptionOnScreenOnly | CG.kCGWindowListExcludeDesktopElements
    windows = []
    for info in CG.CGWindowListCopyWindowInfo(options, CG.kCGNullWindowID) or ():
        pid = int(info[CG.kCGWindowOwnerPID])
        if pid == os.getpid() or info[CG.kCGWindowLayer] != 0 or not info[CG.kCGWindowAlpha]:
            continue
        bounds = info[CG.kCGWindowBounds]
        windows.append(
            {
                "window_id": int(info[CG.kCGWindowNumber]),
                "pid": pid,
                "app": str(info.get(CG.kCGWindowOwnerName, "")),
                "title": str(info.get(CG.kCGWindowName, "")),
                "x": round(bounds["X"]),
                "y": round(bounds["Y"]),
                "width": round(bounds["Width"]),
                "height": round(bounds["Height"]),
            }
        )
    return windows


def _attribute(element, name):
    if element is not None:
        error, value = AX.AXUIElementCopyAttributeValue(element, name, None)
        if not error:
            return value


def _bounds(element):
    result = {}
    for attribute, kind, fields in (
        ("AXPosition", AX.kAXValueCGPointType, ("x", "y")),
        ("AXSize", AX.kAXValueCGSizeType, ("width", "height")),
    ):
        value = _attribute(element, attribute)
        if value is None:
            return {}
        ok, pair = AX.AXValueGetValue(value, kind, None)
        if not ok:
            return {}
        result.update(zip(fields, map(round, pair)))
    return result


def _focused():
    return _attribute(AX.AXUIElementCreateSystemWide(), "AXFocusedUIElement")


def element_at(x=None, y=None):
    """Return target identity without reading its text value or selected text."""
    if x is None and y is None:
        element = _focused()
    else:
        error, element = AX.AXUIElementCopyElementAtPosition(
            AX.AXUIElementCreateSystemWide(), x, y, None
        )
        if error:
            return {}
    if element is None:
        return {}
    error, pid = AX.AXUIElementGetPid(element, None)
    if error:
        return {}
    subrole = str(_attribute(element, "AXSubrole") or "")
    label = ""
    if subrole != "AXSecureTextField":
        label = _attribute(element, "AXTitle") or _attribute(element, "AXDescription") or ""
    return {
        "pid": pid,
        "role": str(_attribute(element, "AXRole") or ""),
        "subrole": subrole,
        "label": str(label),
        "identifier": str(_attribute(element, "AXIdentifier") or ""),
        **_bounds(element),
    }


def get_active_window():
    app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    if app is None:
        return {}
    pid = app.processIdentifier()
    return next((w for w in list_windows() if w["pid"] == pid), {})


async def focus_window(window_id, check):
    window = next((w for w in list_windows() if w["window_id"] == window_id), None)
    if not window:
        raise ValueError("Window is no longer visible")
    pid = window["pid"]
    app = AX.AXUIElementCreateApplication(pid)
    # AX exposes no public CGWindowID. Never guess between matching windows.
    matches = []
    for item in _attribute(app, "AXWindows") or ():
        bounds = _bounds(item)
        if bounds and all(abs(window[k] - v) <= 1 for k, v in bounds.items()):
            matches.append(item)
    if len(matches) > 1 and window["title"]:
        matches = [item for item in matches if _attribute(item, "AXTitle") == window["title"]]
    if len(matches) != 1:
        raise RuntimeError("Cannot uniquely identify the window. Refresh the window list.")
    running = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
    check()
    if not running or not running.activateWithOptions_(0):
        raise RuntimeError("Could not activate the application")
    check()
    if AX.AXUIElementPerformAction(matches[0], "AXRaise"):
        raise RuntimeError("Could not raise the requested window")
    for _ in range(20):
        await asyncio.sleep(0.05)
        if get_active_window().get("window_id") == window_id:
            return
    raise RuntimeError("The requested window did not become active")


def resolve_app(name: str) -> Path:
    """Match an installed app before issuing any launch request."""
    name = name.strip()
    folded = name.casefold()
    key = folded.removesuffix(".app")
    if not key or any(c in name for c in "/:\x00"):
        raise ValueError("Provide an app's display name, file name or bundle ID.")
    roots = [Path("/Applications"), Path("/System/Applications"), Path.home() / "Applications"]
    roots += [root / "Utilities" for root in roots]
    roots.append(Path("/System/Library/CoreServices"))
    matches = {}
    with objc.autorelease_pool():
        for root in roots:
            for path in root.glob("*.app"):
                bundle = AppKit.NSBundle.bundleWithPath_(str(path))
                if not bundle:
                    continue
                identifier = str(bundle.bundleIdentifier() or "")
                names = (
                    path.stem,
                    bundle.objectForInfoDictionaryKey_("CFBundleDisplayName"),
                    bundle.objectForInfoDictionaryKey_("CFBundleName"),
                )
                if identifier.casefold() == folded or any(
                    isinstance(label, str) and label.casefold() == key for label in names
                ):
                    path = path.resolve()
                    if path.suffix.lower() == ".app" and path.is_dir():
                        matches[path] = identifier

        # Launch Services can also find apps installed outside the standard folders.
        if not matches:
            workspace = AppKit.NSWorkspace.sharedWorkspace()
            for url in workspace.URLsForApplicationsWithBundleIdentifier_(name):
                path = Path(url.path()).resolve()
                if path.suffix.lower() == ".app" and path.is_dir():
                    matches[path] = name
    if not matches:
        raise ValueError(
            f"No app found for {name!r}. Check the display name, file name or bundle ID."
        )
    if len(matches) > 1:
        choices = ", ".join(sorted(f"{p.name} {bid}".strip() for p, bid in matches.items()))
        raise ValueError(
            f"Multiple apps match {name!r} ({choices}). Check the file name or bundle ID."
        )
    return next(iter(matches))


async def open_app(path: Path, check):
    workspace = AppKit.NSWorkspace.sharedWorkspace()
    url = AppKit.NSURL.fileURLWithPath_(str(path))
    config = AppKit.NSWorkspaceOpenConfiguration.configuration()
    config.setActivates_(True)
    loop = asyncio.get_running_loop()
    opened = loop.create_future()

    def completed(app, error):
        def resolve():
            if not opened.done():
                opened.set_result(app if error is None else None)

        if not loop.is_closed():
            loop.call_soon_threadsafe(resolve)

    check()
    workspace.openApplicationAtURL_configuration_completionHandler_(url, config, completed)
    if await asyncio.wait_for(opened, 10) is None:
        raise RuntimeError("Application could not be opened")


def _post(event, check=None):
    CG.CGEventSetIntegerValueField(event, CG.kCGEventSourceUserData, SOURCE_TAG)
    if check is not None:
        check()
    CG.CGEventPost(CG.kCGHIDEventTap, event)


def _mouse(kind, point, button=CG.kCGMouseButtonLeft, count=1):
    event = CG.CGEventCreateMouseEvent(None, kind, point, button)
    CG.CGEventSetIntegerValueField(event, CG.kCGMouseEventClickState, count)
    CG.CGEventSetFlags(event, 0)
    return event


async def mouse_click(x, y, check, button="left", count=1):
    if button == "left":
        key, down, up = CG.kCGMouseButtonLeft, CG.kCGEventLeftMouseDown, CG.kCGEventLeftMouseUp
    elif button == "right":
        key, down, up = CG.kCGMouseButtonRight, CG.kCGEventRightMouseDown, CG.kCGEventRightMouseUp
    else:
        raise ValueError("Expected left or right mouse button")
    if count not in (1, 2):
        raise ValueError("Expected one or two clicks")
    for i in range(1, count + 1):
        release = _mouse(up, (x, y), key, i)
        _post(_mouse(down, (x, y), key, i), check)
        try:
            await asyncio.sleep(0.03)
        finally:
            _post(release)
        if i < count:
            await asyncio.sleep(0.05)


async def mouse_drag(x1, y1, x2, y2, check):
    point = (x1, y1)
    _post(_mouse(CG.kCGEventLeftMouseDown, point), check)
    try:
        for i in range(1, 25):
            await asyncio.sleep(1 / 60)
            next_point = (x1 + (x2 - x1) * i / 24, y1 + (y2 - y1) * i / 24)
            _post(_mouse(CG.kCGEventLeftMouseDragged, next_point), check)
            point = next_point
    finally:
        _post(_mouse(CG.kCGEventLeftMouseUp, point))


# Physical ANSI key codes from macOS Events.h. Unicode text uses a separate path.
# fmt: off
_KEYS = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
    "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28,
    "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "enter": 36,
    "return": 36, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43,
    "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48, "space": 49, "`": 50, "delete": 51,
    "backspace": 51, "esc": 53, "escape": 53, "home": 115, "pageup": 116,
    "forward_delete": 117, "end": 119, "pagedown": 121, "left": 123, "right": 124,
    "down": 125, "up": 126,
}
# fmt: on
_MODIFIERS = {
    "cmd": (55, CG.kCGEventFlagMaskCommand),
    "shift": (56, CG.kCGEventFlagMaskShift),
    "alt": (58, CG.kCGEventFlagMaskAlternate),
    "ctrl": (59, CG.kCGEventFlagMaskControl),
}


def _key(code, down, flags=0, text=""):
    event = CG.CGEventCreateKeyboardEvent(None, code, down)
    CG.CGEventSetFlags(event, flags)
    if text:
        units = len(text.encode("utf-16-le")) // 2
        CG.CGEventKeyboardSetUnicodeString(event, units, text)
    return event


async def hotkey(keys, check):
    if not keys or not all(isinstance(k, str) for k in keys):
        raise ValueError("Expected key names")
    *modifiers, key = [k.lower() for k in keys]
    if (
        key not in _KEYS
        or len(set(modifiers)) != len(modifiers)
        or not set(modifiers) <= _MODIFIERS.keys()
    ):
        raise ValueError("Expected unique cmd, shift, alt or ctrl modifiers and a final key")
    flags = 0
    releases = []
    try:
        for modifier in modifiers:
            code, mask = _MODIFIERS[modifier]
            release = _key(code, False, flags)
            flags |= mask
            _post(_key(code, True, flags), check)
            releases.append(release)
        release = _key(_KEYS[key], False, flags)
        _post(_key(_KEYS[key], True, flags), check)
        releases.append(release)
        await asyncio.sleep(0.02)
    finally:
        for release in reversed(releases):
            _post(release)


async def type_text(text, check):
    if not text or any(ord(c) < 32 or 127 <= ord(c) <= 159 or c in "\u2028\u2029" for c in text):
        raise ValueError("Use press_key for control characters")
    focused = _focused()
    if focused is None or _attribute(focused, "AXSubrole") == "AXSecureTextField":
        raise RuntimeError("Missing or secure input target")
    for start in range(0, len(text), 8):
        current = _focused()
        if current is None or not CFEqual(focused, current):
            raise RuntimeError("Input focus changed during typing")
        part = text[start : start + 8]
        release = _key(0, False, text=part)
        _post(_key(0, True, text=part), check)
        _post(release)
        await asyncio.sleep(0.03)


async def perform(name, args, check):
    """Perform one validated action. Releases must still run after a user interruption."""
    check()
    if name == "mouse_move":
        _post(_mouse(CG.kCGEventMouseMoved, (args["x"], args["y"])), check)
    elif name == "mouse_scroll":
        event = CG.CGEventCreateScrollWheelEvent2(
            None, CG.kCGScrollEventUnitPixel, 2, args["dy"], args["dx"], 0
        )
        CG.CGEventSetFlags(event, 0)
        _post(event, check)
    elif name == "press_key":
        await hotkey([args["key"]], check)
    elif name == "mouse_click":
        await mouse_click(**args, check=check)
    elif name == "mouse_drag":
        await mouse_drag(**args, check=check)
    elif name == "type_text":
        await type_text(**args, check=check)
    elif name == "hotkey":
        await hotkey(**args, check=check)
    elif name == "focus_window":
        await focus_window(**args, check=check)
    elif name == "open_app":
        await open_app(**args, check=check)
    else:
        raise ValueError("Unsupported desktop action")
