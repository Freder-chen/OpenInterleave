"""Launch a floating macOS assistant from the terminal."""

import platform
import signal
import sys
from time import monotonic

if sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0]) < 14:
    raise SystemExit("The desktop demo requires macOS 14 or later.")

import AppKit
import ApplicationServices as AX
import CoreFoundation as CF
import Quartz as CG
from native import SOURCE_TAG
from panel import Panel
from PyObjCTools.AppHelper import callAfter, callLater
from session import SYSTEM, Session

import openinterleave.protocol as protocols
from openinterleave import Runtime
from openinterleave.backend import OpenAICompletionsBackend


class StopShortcut:
    """Observe only key-down events. Do not consume or record typed text."""

    def __init__(self, stop):
        self.stop = stop
        self.last_escape = None
        self.tap = None

    def key_down(self, proxy, kind, event, context):
        if kind in (CG.kCGEventTapDisabledByTimeout, CG.kCGEventTapDisabledByUserInput):
            self.stop()
            CG.CGEventTapEnable(self.tap, True)
        elif kind == CG.kCGEventKeyDown:
            if CG.CGEventGetIntegerValueField(event, CG.kCGEventSourceUserData) == SOURCE_TAG:
                return event
            if CG.CGEventGetIntegerValueField(event, CG.kCGKeyboardEventKeycode) != 53:
                self.last_escape = None
            elif not CG.CGEventGetIntegerValueField(event, CG.kCGKeyboardEventAutorepeat):
                now = monotonic()
                if self.last_escape and now - self.last_escape <= 1:
                    self.last_escape = None
                    self.stop()
                else:
                    self.last_escape = now
        return event

    def install(self):
        if self.tap or not CG.CGPreflightListenEventAccess():
            return
        self.tap = CG.CGEventTapCreate(
            CG.kCGSessionEventTap,
            CG.kCGHeadInsertEventTap,
            CG.kCGEventTapOptionListenOnly,
            1 << CG.kCGEventKeyDown,
            self.key_down,
            None,
        )
        if self.tap:
            self.source = CF.CFMachPortCreateRunLoopSource(None, self.tap, 0)
            CF.CFRunLoopAddSource(CF.CFRunLoopGetMain(), self.source, CF.kCFRunLoopCommonModes)
            CG.CGEventTapEnable(self.tap, True)

    def close(self):
        if self.tap:
            CF.CFRunLoopRemoveSource(CF.CFRunLoopGetMain(), self.source, CF.kCFRunLoopCommonModes)
            CF.CFMachPortInvalidate(self.tap)
            self.tap = None

    def missing(self):
        permissions = []
        if not CG.CGPreflightScreenCaptureAccess():
            permissions.append("Screen Recording")
        if not AX.AXIsProcessTrusted() or not CG.CGPreflightPostEventAccess():
            permissions.append("Accessibility")
        if not self.tap or not CG.CGEventTapIsEnabled(self.tap):
            permissions.append("Input Monitoring")
        return ", ".join(permissions)


def main():
    app = AppKit.NSApplication.sharedApplication()
    # Python.app would otherwise take focus while AppKit finishes launching.
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyProhibited)
    AX.AXUIElementSetMessagingTimeout(AX.AXUIElementCreateSystemWide(), 0.4)
    backend = OpenAICompletionsBackend(
        model="Qwen3.8-27B",
        base_url="http://localhost:8000/v1",
        api_key="EMPTY",
    )
    protocol = protocols.Qwen3p8Protocol(system=SYSTEM)
    runtime = Runtime(backend, protocol, chunk_size=24)
    shortcut = StopShortcut(lambda: session.command("stop"))
    session = Session(runtime, shortcut.missing)

    def command(name, text=""):
        if name == "quit":
            if session.current:
                session.current.cancelled.set()
            app.stop_(None)
            # stop_ only returns from run() after the next event, including on Ctrl+C.
            wake = AppKit.NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
                AppKit.NSEventTypeApplicationDefined, (0, 0), 0, 0, 0, None, 0, 0, 0
            )
            app.postEvent_atStart_(wake, True)
        elif name == "authorize":
            if not CG.CGPreflightScreenCaptureAccess():
                CG.CGRequestScreenCaptureAccess()
                page = "Privacy_ScreenCapture"
            elif not AX.AXIsProcessTrusted() or not CG.CGPreflightPostEventAccess():
                AX.AXIsProcessTrustedWithOptions({AX.kAXTrustedCheckOptionPrompt: True})
                page = "Privacy_Accessibility"
            else:
                CG.CGRequestListenEventAccess()
                page = "Privacy_ListenEvent"
            url = AppKit.NSURL.URLWithString_(
                "x-apple.systempreferences:com.apple.preference.security?" + page
            )
            AppKit.NSWorkspace.sharedWorkspace().openURL_(url)
        else:
            session.command(name, text)

    panel = Panel(command)
    session.start(panel)
    last = None

    def refresh():
        nonlocal last
        shortcut.install()
        missing = shortcut.missing()
        if missing != last:
            panel.set_permissions(missing)
            if missing and not last and session.current and panel.mode == "status":
                session.command("stop", "Task stopped because permissions changed.")
            if panel.mode == "idle":
                panel.update(
                    "idle", "View only · Check permissions" if missing else "OpenInterleave · Ready"
                )
            last = missing
        callLater(2, refresh)

    def launch():
        app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
        panel.show()
        refresh()

    callLater(0.05, launch)
    signal.signal(signal.SIGINT, lambda *_: callAfter(command, "quit"))
    signal.signal(signal.SIGTERM, lambda *_: callAfter(command, "quit"))
    try:
        app.run()
    finally:
        session.command("quit")
        shortcut.close()
        panel.window.orderOut_(None)
        session.thread.join(timeout=5)


if __name__ == "__main__":
    main()
