"""macOS permissions, screen capture, window inspection and interruptible input."""

import asyncio
import os
from concurrent.futures import Future
from pathlib import Path

import AppKit
import ApplicationServices as AX
import objc
import Quartz as CG
import ScreenCaptureKit as SC
from CoreFoundation import CFEqual
from Foundation import NSMutableData

SOURCE_TAG = 0x4F494E54  # Let the panel ignore input posted by the agent.


def _can_control():
    return AX.AXIsProcessTrusted() and CG.CGPreflightPostEventAccess()


def missing_permissions():
    missing = []
    if not CG.CGPreflightScreenCaptureAccess():
        missing.append("Screen Recording")
    if not _can_control():
        missing.append("Accessibility")
    return ", ".join(missing)


def request_permissions():
    if not CG.CGPreflightScreenCaptureAccess():
        CG.CGRequestScreenCaptureAccess()
        page = "Privacy_ScreenCapture"
    elif not _can_control():
        AX.AXIsProcessTrustedWithOptions({AX.kAXTrustedCheckOptionPrompt: True})
        page = "Privacy_Accessibility"
    else:
        return
    url = AppKit.NSURL.URLWithString_(
        "x-apple.systempreferences:com.apple.preference.security?" + page
    )
    AppKit.NSWorkspace.sharedWorkspace().openURL_(url)


async def _request(method, *args, failure="Screen capture failed. Check Screen Recording access."):
    """Bridge a one-shot macOS callback to asyncio, including late replies after cancellation."""
    future = Future()

    def complete(value, error):
        if not future.set_running_or_notify_cancel():
            return
        if error or value is None:
            future.set_exception(RuntimeError(failure))
        else:
            future.set_result(value)

    method(*args, complete)
    return await asyncio.wait_for(asyncio.wrap_future(future), 10)


def _display_bounds(display_id):
    bounds = CG.CGDisplayBounds(display_id)
    return {
        "x": int(bounds.origin.x),
        "y": int(bounds.origin.y),
        "width": int(bounds.size.width),
        "height": int(bounds.size.height),
    }


def display_layout() -> list[dict]:
    """Global Quartz points, independent of Retina scale and JPEG size."""
    error, _, count = CG.CGGetActiveDisplayList(0, objc.NULL, None)
    if error or not count:
        raise RuntimeError("No active displays found.")
    error, ids, actual = CG.CGGetActiveDisplayList(count, None, None)
    if error or actual != count:
        raise RuntimeError("The display list changed. Check the screens again.")
    layout = [{"display_id": d, **_display_bounds(d)} for d in sorted(ids)]
    if any(d["width"] <= 0 or d["height"] <= 0 for d in layout):
        raise RuntimeError("Invalid display size. Check the screens again.")
    return layout


def _thumbnail(image) -> bytes:
    """Reduce a local screen sample to a grid of brightness values."""
    width, height = 48, 27
    pixels = bytearray(width * height)
    context = CG.CGBitmapContextCreate(
        pixels,
        width,
        height,
        8,
        width,
        CG.CGColorSpaceCreateDeviceGray(),
        CG.kCGImageAlphaNone,
    )
    CG.CGContextDrawImage(context, ((0, 0), (width, height)), image)
    return bytes(pixels)


def screen_changed(before, after):
    """Ignore minor pixel noise and small isolated changes such as a blinking caret."""
    old_layout, old_frames = before
    layout, frames = after
    if old_layout != layout:
        return True
    return any(
        sum(abs(a - b) >= 20 for a, b in zip(old, new, strict=True)) >= len(old) * 0.02
        for old, new in zip(old_frames, frames, strict=True)
    )


def target_pixels(frame, display_id, x, y):
    """Sample a 96 × 40 point region in the image the model saw."""
    layout, images = frame
    for display, jpeg in zip(layout, images, strict=True):
        if display["display_id"] != display_id:
            continue
        with objc.autorelease_pool():
            source = CG.CGImageSourceCreateWithData(jpeg, None)
            image = CG.CGImageSourceCreateImageAtIndex(source, 0, None) if source else None
            if image is None:
                break
            sx = CG.CGImageGetWidth(image) / display["width"]
            sy = CG.CGImageGetHeight(image) / display["height"]
            origin = ((x - display["x"] - 48) * sx, (y - display["y"] - 20) * sy)
            crop = CG.CGImageCreateWithImageInRect(image, (origin, (96 * sx, 40 * sy)))
            if crop is not None:
                return bytes(CG.CGDataProviderCopyData(CG.CGImageGetDataProvider(crop)))
    raise RuntimeError("Cannot verify the target. Locate it again.")


async def _image(display, bounds, excluded, preview):
    # Excluding the entire process also covers popovers opened during capture.
    with objc.autorelease_pool():
        source = SC.SCContentFilter.alloc().initWithDisplay_excludingApplications_exceptingWindows_(
            display, excluded, []
        )
        if source is None:
            raise RuntimeError("Could not exclude the panel from the screenshot.")
        width, height = bounds["width"], bounds["height"]
        scale = min(source.pointPixelScale(), (192 if preview else 1600) / max(width, height))
        config = SC.SCStreamConfiguration.alloc().init()
        config.setWidth_(round(width * scale))
        config.setHeight_(round(height * scale))
        config.setShowsCursor_(not preview)

    image = await _request(
        SC.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_,
        source,
        config,
    )
    with objc.autorelease_pool():
        if preview:
            return _thumbnail(image)
        data = NSMutableData.data()
        dest = CG.CGImageDestinationCreateWithData(data, "public.jpeg", 1, None)
        quality = {CG.kCGImageDestinationLossyCompressionQuality: 0.85}
        CG.CGImageDestinationAddImage(dest, image, quality)
        if not CG.CGImageDestinationFinalize(dest):
            raise RuntimeError("Could not encode the screenshot as JPEG.")
        return bytes(data)


async def capture(*, preview=False) -> tuple[list[dict], list[bytes]]:
    """Return local brightness grids for monitoring or JPEGs for an explicit visual check."""
    if not CG.CGPreflightScreenCaptureAccess():
        raise RuntimeError("Allow Screen Recording in System Settings.")
    layout = display_layout()
    content = await _request(SC.SCShareableContent.getShareableContentWithCompletionHandler_)
    with objc.autorelease_pool():
        excluded = [app for app in content.applications() if app.processID() == os.getpid()]
        if not excluded:
            raise RuntimeError("Capture canceled. Could not exclude the panel.")
        displays = {screen.displayID(): screen for screen in content.displays()}
    if any(d["display_id"] not in displays for d in layout):
        raise RuntimeError("Could not access all displays. Try again.")
    images = await asyncio.gather(
        *(_image(displays[d["display_id"]], d, excluded, preview) for d in layout)
    )
    if display_layout() != layout:
        raise RuntimeError("The display layout changed during capture. Try again.")
    return layout, images


def get_mouse_position():
    event = CG.CGEventCreate(None)
    if event is None:
        raise RuntimeError("No macOS desktop session is available.")
    point = CG.CGEventGetLocation(event)
    error, displays, count = CG.CGGetDisplaysWithPoint(point, 1, None, None)
    if error or not count:
        raise RuntimeError("No active display under the mouse pointer.")

    return {"x": point.x, "y": point.y, "unit": "points", "display": _display_bounds(displays[0])}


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
    if not AX.AXIsProcessTrusted():
        return {}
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


async def focus_window(window, check):
    """Raise the exact window already checked against the last window list."""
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
        if get_active_window().get("window_id") == window["window_id"]:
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
    check()
    await _request(
        workspace.openApplicationAtURL_configuration_completionHandler_,
        url,
        config,
        failure="Application could not be opened",
    )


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


def parse_hotkey(keys):
    if not keys or not all(isinstance(k, str) for k in keys):
        raise ValueError("Expected key names")
    *modifiers, key = [k.lower() for k in keys]
    if (
        key not in _KEYS
        or len(set(modifiers)) != len(modifiers)
        or not set(modifiers) <= _MODIFIERS.keys()
    ):
        raise ValueError("Expected unique cmd, shift, alt or ctrl modifiers and a final key")
    return modifiers, key


async def hotkey(keys, check):
    modifiers, key = parse_hotkey(keys)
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


def validate_text(text):
    if not text or any(ord(c) < 32 or 127 <= ord(c) <= 159 or c in "\u2028\u2029" for c in text):
        raise ValueError("Use press_key for control characters")


async def type_text(text, check):
    validate_text(text)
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


_ACTIONS = {
    fn.__name__: fn for fn in (mouse_click, mouse_drag, type_text, hotkey, focus_window, open_app)
}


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
    elif name in _ACTIONS:
        await _ACTIONS[name](**args, check=check)
    else:
        raise ValueError("Unsupported desktop action")
