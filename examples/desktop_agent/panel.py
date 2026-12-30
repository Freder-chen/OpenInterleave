"""Main-thread AppKit controls for the desktop agent."""

import signal
from functools import cache

import AppKit as A
import objc
from PyObjCTools.AppHelper import callAfter, callLater

from . import native

WIDTH, HEIGHT = 432, 74
HISTORY = 272
CONTROLS_Y = HEIGHT - 30


def color(rgb, alpha=1.0):
    r, g, b = bytes.fromhex(rgb)
    return A.NSColor.colorWithSRGBRed_green_blue_alpha_(r / 255, g / 255, b / 255, alpha)


INK = color("21272D")
MUTED = color("444E59")
GRAPHITE = color("39434C")
TEAL = color("286D63")
AMBER = color("895714")
RED = color("AC4143")
MESSAGES = {
    "user": ("You", TEAL),
    "reasoning": ("Thinking", MUTED),
    "reply": ("Assistant", GRAPHITE),
    "tool": ("Tool", MUTED),
    "error": ("Error", RED),
}


class DesktopPanelWindow(A.NSPanel):
    def canBecomeKeyWindow(self):
        return True

    def canBecomeMainWindow(self):
        return False

    def mouseEntered_(self, event):
        self.panel.hovered = True
        self.panel.update_background()

    def mouseExited_(self, event):
        self.panel.hovered = False
        self.panel.update_background()

    def sendEvent_(self, event):
        if event.type() == A.NSEventTypeLeftMouseDown:
            view = self.contentView().hitTest_(event.locationInWindow())
            while view and not isinstance(view, A.NSButton):
                if view is self.panel.input_box:
                    self.panel.pause()
                    break
                view = view.superview()
            if event.clickCount() > 1 and view is self.panel.primary:
                # A double click must not trigger the next action on the same button.
                return
            if view is None:
                point = self.panel.bar.convertPoint_fromView_(event.locationInWindow(), None)
                # Leave the outer edges to AppKit for window resizing.
                width = self.panel.bar.bounds().size.width
                if 6 <= point.x < width - 6 and CONTROLS_Y <= point.y < HEIGHT - 6:
                    self.performWindowDragWithEvent_(event)
                    return
        objc.super(DesktopPanelWindow, self).sendEvent_(event)

    def performKeyEquivalent_(self, event):
        # A terminal-launched app has no Edit menu to dispatch these shortcuts.
        editor = self.panel.input.currentEditor()
        if editor and event.modifierFlags() & A.NSEventModifierFlagCommand:
            actions = {
                "a": editor.selectAll_,
                "c": editor.copy_,
                "v": editor.paste_,
                "x": editor.cut_,
            }
            action = actions.get(event.charactersIgnoringModifiers())
            if action:
                action(None)
                return True
        return objc.super(DesktopPanelWindow, self).performKeyEquivalent_(event)

    @objc.IBAction
    def clicked_(self, sender):
        self.panel.clicked(sender.identifier())

    @objc.IBAction
    def selectWindow_(self, sender):
        self.panel.select_window(sender.tag())

    def controlTextDidBeginEditing_(self, notification):
        # Keyboard navigation and paste can start editing without a mouse click.
        self.panel.pause()

    def controlTextDidChange_(self, notification):
        self.panel.update_primary()


def subview(parent, kind, frame=None, resize=A.NSViewWidthSizable):
    view = kind.alloc().initWithFrame_(frame or parent.bounds())
    view.setAutoresizingMask_(resize)
    parent.addSubview_(view)
    return view


def label(parent, frame, text, size, tint=INK, weight=A.NSFontWeightRegular):
    field = A.NSTextField.labelWithString_(text)
    field.setFrame_(frame)
    field.setFont_(A.NSFont.systemFontOfSize_weight_(size, weight))
    field.setTextColor_(tint)
    field.setLineBreakMode_(A.NSLineBreakByTruncatingTail)
    parent.addSubview_(field)
    return field


def rounded(view, radius, fill=None, border=None):
    view.setWantsLayer_(True)
    layer = view.layer()
    layer.setCornerRadius_(radius)
    layer.setMasksToBounds_(True)
    if fill:
        layer.setBackgroundColor_(fill.CGColor())
    if border:
        layer.setBorderWidth_(0.75)
        layer.setBorderColor_(border.CGColor())


def set_icon(button, title, symbol):
    button.setToolTip_(title)
    button.setAccessibilityLabel_(title)
    button.setImage_(A.NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, title))


@cache
def message_style(kind):
    """Build each label and its aligned paragraph styles once."""
    title, tint = MESSAGES[kind]
    secondary = kind in ("tool", "reasoning")
    indent = 56
    style = A.NSMutableParagraphStyle.alloc().init()
    tab = A.NSTextTab.alloc().initWithTextAlignment_location_options_(
        A.NSTextAlignmentLeft, indent, {}
    )
    style.setTabStops_([tab])
    style.setHeadIndent_(indent)
    style.setParagraphSpacingBefore_(6)
    heading = A.NSAttributedString.alloc().initWithString_attributes_(
        title + "\t",
        {
            A.NSFontAttributeName: A.NSFont.systemFontOfSize_weight_(11, A.NSFontWeightSemibold),
            A.NSForegroundColorAttributeName: tint,
            A.NSParagraphStyleAttributeName: style,
        },
    )
    body = {
        A.NSFontAttributeName: A.NSFont.systemFontOfSize_(12 if secondary else 13),
        A.NSForegroundColorAttributeName: MUTED if secondary else INK,
        A.NSParagraphStyleAttributeName: style,
    }
    continuation = style.mutableCopy()
    continuation.setFirstLineHeadIndent_(indent)
    continuation.setParagraphSpacingBefore_(0)
    return heading, body, continuation


class Panel:
    """Present status and conversation above the user's apps."""

    def __init__(self, on_command):
        self.app = A.NSApplication.sharedApplication()
        # Keep the foreground app focused while Python.app finishes launching.
        self.app.setActivationPolicy_(A.NSApplicationActivationPolicyProhibited)
        self.command = on_command
        self.target = None
        self.mode = None
        self.expanded = False
        self.hovered = False
        self.expanded_height = HEIGHT + HISTORY
        self.live_range = None
        self._build_window()
        self._build_controls()
        self._build_history()
        self.update("idle", "OpenInterleave")

    def run(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: callAfter(self.quit))
        callLater(0.05, self.show)
        try:
            self.app.run()
        finally:
            self.window.orderOut_(None)

    def quit(self):
        if self.mode in ("status", "paused", "ready"):
            self.command("stop")
        self.app.stop_(None)
        # AppKit leaves run() only after the next event, including on Ctrl+C.
        wake = A.NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
            A.NSEventTypeApplicationDefined, (0, 0), 0, 0, 0, None, 0, 0, 0
        )
        self.app.postEvent_atStart_(wake, True)

    def _build_window(self):
        window = DesktopPanelWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            A.NSMakeRect(0, 0, WIDTH, HEIGHT),
            A.NSWindowStyleMaskNonactivatingPanel | A.NSWindowStyleMaskResizable,
            A.NSBackingStoreBuffered,
            False,
        )
        self.window = window
        window.panel = self
        self.max_size = window.maxSize()
        window.setMinSize_((WIDTH, HEIGHT))
        window.setMaxSize_((self.max_size.width, HEIGHT))
        window.setTitle_("OpenInterleave")
        window.setReleasedWhenClosed_(False)
        window.setBecomesKeyOnlyIfNeeded_(True)
        window.setHidesOnDeactivate_(False)
        window.setFloatingPanel_(True)
        window.setLevel_(A.NSFloatingWindowLevel)
        window.setCollectionBehavior_(
            A.NSWindowCollectionBehaviorCanJoinAllSpaces
            | A.NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        window.setOpaque_(False)
        window.setBackgroundColor_(A.NSColor.clearColor())
        window.setHasShadow_(False)
        window.setAppearance_(A.NSAppearance.appearanceNamed_(A.NSAppearanceNameAqua))
        root = A.NSView.alloc().initWithFrame_(window.frame())
        window.setContentView_(root)
        rounded(root, 17, border=color("202933", 0.16))
        fill = A.NSViewWidthSizable | A.NSViewHeightSizable
        self.glass = subview(root, A.NSVisualEffectView, resize=fill)
        self.glass.setMaterial_(A.NSVisualEffectMaterialSidebar)
        self.glass.setBlendingMode_(A.NSVisualEffectBlendingModeBehindWindow)
        self.glass.setState_(A.NSVisualEffectStateActive)
        self.wash = subview(root, A.NSView, resize=fill)
        rounded(self.wash, 0, A.NSColor.whiteColor())

        tracking = (
            A.NSTrackingMouseEnteredAndExited | A.NSTrackingActiveAlways | A.NSTrackingInVisibleRect
        )
        root.addTrackingArea_(
            A.NSTrackingArea.alloc().initWithRect_options_owner_userInfo_(
                root.bounds(), tracking, window, None
            )
        )

    def _build_controls(self):
        window = self.window
        root = window.contentView()
        self.bar = bar = subview(root, A.NSView, resize=A.NSViewWidthSizable | A.NSViewMinYMargin)
        self.dot = label(bar, ((13, 49), (10, 14)), "●", 8, TEAL)
        self.picker = self.button(bar, "window", "Choose window ▾", 26, width=148, tint=TEAL)
        self.picker.setAutoresizingMask_(A.NSViewMaxXMargin)
        self.picker.setAlignment_(A.NSTextAlignmentLeft)
        self.picker.cell().setLineBreakMode_(A.NSLineBreakByTruncatingTail)
        self.header = label(
            bar, ((180, 47), (WIDTH - 280, 18)), "", 12, GRAPHITE, A.NSFontWeightMedium
        )
        self.header.setAutoresizingMask_(A.NSViewWidthSizable)
        self.toggle = self.button(bar, "expand", "Show chat", WIDTH - 94, "chevron.down")
        self.stop = self.button(bar, "stop", "Stop", WIDTH - 65, "stop.circle")
        self.button(bar, "quit", "Quit", WIDTH - 36, "xmark")

        self.input_box = box = subview(bar, A.NSView, ((8, 8), (WIDTH - 16, 34)))
        rounded(box, 11, color("FFFFFF", 0.56), color("202933", 0.09))
        self.input = field = subview(box, A.NSTextField, ((10, 6), (WIDTH - 66, 21)))
        field.setBezeled_(False)
        field.setDrawsBackground_(False)
        field.setFocusRingType_(A.NSFocusRingTypeNone)
        field.setUsesSingleLineMode_(True)
        field.setFont_(A.NSFont.systemFontOfSize_(13))
        field.setTextColor_(INK)
        field.setPlaceholderAttributedString_(
            A.NSAttributedString.alloc().initWithString_attributes_(
                "Ask anything or change the task...",
                {A.NSForegroundColorAttributeName: color("626B75")},
            )
        )
        field.setEnabled_(False)
        field.setIdentifier_("send")
        field.setDelegate_(window)
        field.setTarget_(window)
        field.setAction_("clicked:")
        field.cell().setSendsActionOnEndEditing_(False)
        self.primary = self.button(box, "primary", "Send", WIDTH - 47, "arrow.up", y=4, width=26)
        rounded(self.primary, 13)
        self.auth = self.button(
            box, "authorize", "Permissions", WIDTH - 140, y=4, width=88, tint=AMBER
        )

    def _build_history(self):
        frame = ((14, 14), (WIDTH - 28, HISTORY - 22))
        self.scroll = scroll = subview(self.window.contentView(), A.NSScrollView, frame)
        scroll.setDrawsBackground_(False)
        scroll.setHasVerticalScroller_(True)
        scroll.setScrollerStyle_(A.NSScrollerStyleOverlay)
        self.log = log = A.NSTextView.alloc().initWithFrame_(scroll.bounds())
        log.setEditable_(False)
        log.setDrawsBackground_(False)
        log.setVerticallyResizable_(True)
        log.setHorizontallyResizable_(False)
        log.setAutoresizingMask_(A.NSViewWidthSizable)
        log.textContainer().setWidthTracksTextView_(True)
        log.setUsesAdaptiveColorMappingForDarkAppearance_(False)
        scroll.setDocumentView_(log)

    def button(self, parent, name, title, x, symbol=None, *, y=CONTROLS_Y, width=28, tint=MUTED):
        button = A.NSButton.buttonWithTitle_target_action_(title, self.window, "clicked:")
        button.setFrame_(((x, y), (width, 26)))
        button.setAutoresizingMask_(A.NSViewMinXMargin)
        button.setIdentifier_(name)
        button.setBordered_(False)
        button.setFont_(A.NSFont.systemFontOfSize_weight_(12, A.NSFontWeightMedium))
        button.setContentTintColor_(tint)
        if symbol:
            size = 15 if name == "stop" else 12
            button.setSymbolConfiguration_(
                A.NSImageSymbolConfiguration.configurationWithPointSize_weight_(
                    size, A.NSFontWeightMedium
                )
            )
            set_icon(button, title, symbol)
            button.setImagePosition_(A.NSImageOnly)
        else:
            button.setToolTip_(title)
        parent.addSubview_(button)
        return button

    def show(self):
        self.app.setActivationPolicy_(A.NSApplicationActivationPolicyAccessory)
        visible = A.NSScreen.mainScreen().visibleFrame()
        width = self.window.frame().size.width
        self.window.setFrameTopLeftPoint_((A.NSMidX(visible) - width / 2, A.NSMaxY(visible) - 10))
        self.refresh_permissions()
        self.window.orderFrontRegardless()

    def refresh_permissions(self, previous=None):
        missing = native.missing_permissions()
        callLater(2, self.refresh_permissions, missing)
        if missing == previous:
            return
        self.auth.setHidden_(not missing)
        self.auth.setToolTip_(f"Enable {missing}" if missing else "")
        width = self.input_box.bounds().size.width
        extra = self.auth.frame().size.width + 4 if missing else 0
        self.input.setFrameSize_((width - 50 - extra, 21))
        if missing and not previous and self.mode == "status":
            self.command("stop", "Task stopped because permissions changed.")
        if self.mode == "idle":
            self.update("idle", "Check permissions" if missing else "Ready")

    def update_background(self):
        # Only the backdrop fades. Keep the text readable and the panel nonactivating.
        solid = A.NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceTransparency()
        reading = self.expanded or self.hovered or self.window.isKeyWindow()
        self.glass.setAlphaValue_(1 if reading or solid else 0.78)
        self.wash.setAlphaValue_(1 if solid else 0.62 if reading else 0.22)
        self.primary.setContentTintColor_(A.NSColor.whiteColor() if reading else GRAPHITE)
        fill = GRAPHITE if reading else color("2F4050", 0.09)
        self.primary.layer().setBackgroundColor_(fill.CGColor())

    def update_primary(self):
        has_text = bool(self.input.stringValue().strip())
        if not has_text and self.mode == "status":
            action, title, symbol = "pause", "Pause", "pause.fill"
        elif not has_text and self.mode == "paused":
            action, title, symbol = "resume", "Resume", "play.fill"
        else:
            action, title, symbol = "send", "Send", "arrow.up"
        self.primary.setIdentifier_(action)
        self.primary.setEnabled_((has_text and self.target is not None) or action != "send")
        set_icon(self.primary, title, symbol)

    def choose_window(self):
        self.pause()
        self.windows = native.list_windows()
        menu = A.NSMenu.alloc().initWithTitle_("Choose window")
        menu.setAutoenablesItems_(False)
        for i, (label, window) in enumerate(self.windows):
            item = menu.addItemWithTitle_action_keyEquivalent_(label, "selectWindow:", "")
            item.setTag_(i)
            item.setTarget_(self.window)
            item.setState_(
                A.NSControlStateValueOn if window == self.target else A.NSControlStateValueOff
            )
        if not self.windows:
            menu.addItemWithTitle_action_keyEquivalent_(
                "No windows available", None, ""
            ).setEnabled_(False)
        menu.popUpMenuPositioningItem_atLocation_inView_(
            None, (0, self.picker.bounds().size.height), self.picker
        )

    def select_window(self, index):
        label, target = self.windows[index]
        if target != self.target:
            # Stop before changing the binding. Never carry a prompt across windows.
            if self.target is not None:
                self.command("stop")
                self.log.setString_("")
                self.input.setStringValue_("")
            self.target = target
            self.input.setEnabled_(True)
            self.update("idle", "Ready")
        self.picker.setTitle_(label + " ▾")
        self.picker.setToolTip_(label)

    def resize_history(self, expanded):
        """Keep the top edge and width, restoring the user's last expanded height."""
        frame = self.window.frame()
        screen = self.window.screen() or A.NSScreen.mainScreen()
        visible = screen.visibleFrame()
        if expanded:
            height = min(self.expanded_height, visible.size.height)
            self.window.setMaxSize_(self.max_size)
            self.window.setMinSize_((WIDTH, HEIGHT + 160))
        else:
            self.expanded_height = frame.size.height
            height = HEIGHT
            self.scroll.setAutoresizingMask_(A.NSViewWidthSizable)
            self.window.setMinSize_((WIDTH, HEIGHT))
            self.window.setMaxSize_((self.max_size.width, HEIGHT))
        bottom = max(A.NSMinY(visible), A.NSMaxY(frame) - height)
        self.window.setFrame_display_(((frame.origin.x, bottom), (frame.size.width, height)), True)
        self.expanded = expanded

    def layout(self, expanded):
        if expanded != self.expanded:
            self.resize_history(expanded)
        width, height = self.window.contentView().bounds().size
        self.update_background()
        self.scroll.setHidden_(not self.expanded)
        # A selectable NSTextView takes keyboard focus even on a nonactivating panel.
        self.log.setSelectable_(self.mode != "status")
        if self.expanded:
            self.scroll.setFrame_(((14, 14), (width - 28, height - HEIGHT - 22)))
            self.scroll.setAutoresizingMask_(A.NSViewWidthSizable | A.NSViewHeightSizable)
        # A completed reply still has a live session that Stop can clear.
        active = self.mode in ("status", "paused", "ready")
        self.stop.setHidden_(not active)
        toggle_x = width - (94 if active else 65)
        self.header.setFrameSize_((toggle_x - 186, 18))
        self.toggle.setFrameOrigin_((toggle_x, CONTROLS_Y))
        self.stop.setContentTintColor_(RED if self.mode == "status" else MUTED)
        set_icon(
            self.toggle,
            "Hide chat" if self.expanded else "Show chat",
            "chevron.up" if self.expanded else "chevron.down",
        )
        self.update_primary()
        if self.expanded:
            self.log.scrollRangeToVisible_((self.log.textStorage().length(), 0))

    def pause(self):
        if self.mode == "status":
            self.command("pause")

    def clicked(self, name):
        if name == "window":
            self.choose_window()
            return
        if name == "expand":
            self.layout(not self.expanded)
            return
        if name == "pause":
            self.pause()
            return
        text = ""
        if name == "send":
            text = self.input.stringValue().strip()
            if not text or self.target is None:
                return
            self.input.setStringValue_("")
            self.update_primary()
        # Give keyboard focus back to the user's app after editing a message.
        if self.window.isKeyWindow():
            self.window.makeFirstResponder_(None)
            self.window.orderOut_(None)
            self.window.orderFrontRegardless()
        if name == "authorize":
            native.request_permissions()
        elif name == "quit":
            self.quit()
        else:
            self.command(name, text)

    def update(self, kind, text=""):
        if kind in ("new_reasoning", "new_reply", "idle", "ready", "paused", "user"):
            self.live_range = None
            kind = kind.removeprefix("new_")
        if kind in MESSAGES:
            self.render_message(kind, text)
            if kind != "error":
                return
        self.header.setStringValue_(text or "Ready")
        self.header.setToolTip_(text)
        tint = {"error": RED, "paused": AMBER}
        self.dot.setTextColor_(tint.get(kind, TEAL))
        if kind != self.mode:
            self.mode = kind
            self.layout(self.expanded or kind == "error")

    def render_message(self, kind, text):
        storage = self.log.textStorage()
        title, body, continuation = message_style(kind)
        block = title.mutableCopy()
        block.appendAttributedString_(
            A.NSAttributedString.alloc().initWithString_attributes_(text.rstrip("\n") + "\n", body)
        )
        first_line = block.string().rangeOfString_("\n").location + 1
        if first_line < block.length():
            block.addAttribute_value_range_(
                A.NSParagraphStyleAttributeName,
                continuation,
                (first_line, block.length() - first_line),
            )
        # A concurrent tool may already have appended text after this block.
        if kind in ("reasoning", "reply"):
            start, length = self.live_range or (storage.length(), 0)
            storage.replaceCharactersInRange_withAttributedString_((start, length), block)
            self.live_range = (start, block.length())
        else:
            storage.appendAttributedString_(block)
        if self.expanded:
            self.log.scrollRangeToVisible_((storage.length(), 0))
