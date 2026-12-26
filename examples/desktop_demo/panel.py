"""Main-thread AppKit controls for the desktop demo."""

import AppKit as A
import objc
import Quartz as CG
from native import SOURCE_TAG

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


def agent_event(event):
    if event.type() in (
        A.NSEventTypeKeyDown,
        A.NSEventTypeKeyUp,
        A.NSEventTypeLeftMouseDown,
        A.NSEventTypeLeftMouseUp,
        A.NSEventTypeRightMouseDown,
        A.NSEventTypeRightMouseUp,
        A.NSEventTypeLeftMouseDragged,
        A.NSEventTypeScrollWheel,
    ):
        cg = event.CGEvent()
        return cg and CG.CGEventGetIntegerValueField(cg, CG.kCGEventSourceUserData) == SOURCE_TAG
    return False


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
        if agent_event(event):
            return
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
        if agent_event(event):
            return True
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

    def controlTextDidChange_(self, notification):
        self.panel.update_primary()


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


class Panel:
    """Present status and conversation above the user's apps."""

    def __init__(self, on_command):
        self.command = on_command
        self.mode = None
        self.expanded = False
        self.hovered = False
        self.expanded_height = HEIGHT + HISTORY
        self.live_range = None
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
        self.glass = glass = A.NSVisualEffectView.alloc().initWithFrame_(root.bounds())
        glass.setMaterial_(A.NSVisualEffectMaterialSidebar)
        glass.setBlendingMode_(A.NSVisualEffectBlendingModeBehindWindow)
        glass.setState_(A.NSVisualEffectStateActive)
        glass.setAutoresizingMask_(A.NSViewWidthSizable | A.NSViewHeightSizable)
        root.addSubview_(glass)
        self.wash = wash = A.NSView.alloc().initWithFrame_(root.bounds())
        wash.setAutoresizingMask_(A.NSViewWidthSizable | A.NSViewHeightSizable)
        wash.setWantsLayer_(True)
        wash.layer().setBackgroundColor_(A.NSColor.whiteColor().CGColor())
        root.addSubview_(wash)

        self.bar = bar = A.NSView.alloc().initWithFrame_(root.bounds())
        bar.setAutoresizingMask_(A.NSViewWidthSizable | A.NSViewMinYMargin)
        root.addSubview_(bar)
        self.dot = label(bar, ((13, 49), (10, 14)), "●", 8, TEAL)
        self.header = label(
            bar, ((26, 47), (WIDTH - 126, 18)), "", 12, GRAPHITE, A.NSFontWeightMedium
        )
        self.header.setAutoresizingMask_(A.NSViewWidthSizable)
        self.toggle = self.button(
            bar, "expand", "Show chat", WIDTH - 94, CONTROLS_Y, 28, MUTED, "chevron.down"
        )
        self.stop = self.button(
            bar, "stop", "Stop", WIDTH - 65, CONTROLS_Y, 28, MUTED, "stop.circle"
        )
        self.stop.setToolTip_("Stop task (press Esc twice)")
        self.button(bar, "quit", "Quit", WIDTH - 36, CONTROLS_Y, 28, MUTED, "xmark")

        self.input_box = box = A.NSView.alloc().initWithFrame_(((8, 8), (WIDTH - 16, 34)))
        box.setAutoresizingMask_(A.NSViewWidthSizable)
        bar.addSubview_(box)
        rounded(box, 11, color("FFFFFF", 0.56), color("202933", 0.09))
        self.input = field = A.NSTextField.alloc().initWithFrame_(((10, 6), (WIDTH - 66, 21)))
        field.setAutoresizingMask_(A.NSViewWidthSizable)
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
        field.setIdentifier_("send")
        field.setDelegate_(window)
        field.setTarget_(window)
        field.setAction_("clicked:")
        field.cell().setSendsActionOnEndEditing_(False)
        box.addSubview_(field)
        self.primary = self.button(
            box, "primary", "Send", WIDTH - 47, 4, 26, A.NSColor.whiteColor(), "arrow.up"
        )
        rounded(self.primary, 13)
        self.auth = self.button(box, "authorize", "Permissions", WIDTH - 140, 4, 88, AMBER)
        self.set_permissions("")

        scroll = A.NSScrollView.alloc().initWithFrame_(((14, 14), (WIDTH - 28, HISTORY - 22)))
        self.scroll = scroll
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
        root.addSubview_(scroll)
        tracking = (
            A.NSTrackingMouseEnteredAndExited | A.NSTrackingActiveAlways | A.NSTrackingInVisibleRect
        )
        root.addTrackingArea_(
            A.NSTrackingArea.alloc().initWithRect_options_owner_userInfo_(
                root.bounds(), tracking, window, None
            )
        )
        self.update("idle", "OpenInterleave")

    def button(self, parent, name, title, x, y, width, tint, symbol=None):
        button = A.NSButton.buttonWithTitle_target_action_(title, self.window, "clicked:")
        button.setFrame_(((x, y), (width, 26)))
        button.setAutoresizingMask_(A.NSViewMinXMargin)
        button.setIdentifier_(name)
        button.setBordered_(False)
        button.setToolTip_(title)
        button.setFont_(A.NSFont.systemFontOfSize_weight_(12, A.NSFontWeightMedium))
        button.setContentTintColor_(tint)
        if symbol:
            size = 15 if name == "stop" else 12
            button.setSymbolConfiguration_(
                A.NSImageSymbolConfiguration.configurationWithPointSize_weight_(
                    size, A.NSFontWeightMedium
                )
            )
            button.setImage_(
                A.NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, title)
            )
            button.setImagePosition_(A.NSImageOnly)
        parent.addSubview_(button)
        return button

    def show(self):
        visible = A.NSScreen.mainScreen().visibleFrame()
        width = self.window.frame().size.width
        self.window.setFrameTopLeftPoint_((A.NSMidX(visible) - width / 2, A.NSMaxY(visible) - 10))
        self.window.orderFrontRegardless()

    def set_permissions(self, text):
        self.auth.setHidden_(not text)
        self.auth.setToolTip_(f"Enable {text}" if text else "")
        width = self.input_box.bounds().size.width
        extra = self.auth.frame().size.width + 4 if text else 0
        self.input.setFrameSize_((width - 50 - extra, 21))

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
        self.primary.setEnabled_(has_text or action != "send")
        self.primary.setToolTip_(title)
        self.primary.setAccessibilityLabel_(title)
        self.primary.setImage_(
            A.NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, title)
        )

    def avoid(self, rect):
        """Move away from a Quartz target, which uses a downward-positive Y axis."""
        x, y, w, h = rect
        top = A.NSMaxY(A.NSScreen.screens()[0].frame())
        target = A.NSInsetRect(((x, top - y - h), (w, h)), -10, -10)
        frame = self.window.frame()
        if not A.NSIntersectsRect(frame, target):
            return True
        visible = self.window.screen().visibleFrame()
        for y in (A.NSMaxY(visible) - frame.size.height - 10, A.NSMinY(visible) + 10):
            for x in (A.NSMinX(visible) + 10, A.NSMaxX(visible) - frame.size.width - 10):
                candidate = ((x, y), frame.size)
                if A.NSContainsRect(visible, candidate) and not A.NSIntersectsRect(
                    candidate, target
                ):
                    self.window.setFrameOrigin_((x, y))
                    return True
        return False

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
        active = self.mode in ("status", "paused")
        self.stop.setHidden_(not active)
        toggle_x = width - (94 if active else 65)
        self.header.setFrameSize_((toggle_x - 32, 18))
        self.toggle.setFrameOrigin_((toggle_x, CONTROLS_Y))
        self.stop.setContentTintColor_(RED if self.mode == "status" else MUTED)
        toggle_label = "Hide chat" if self.expanded else "Show chat"
        self.toggle.setToolTip_(toggle_label)
        self.toggle.setAccessibilityLabel_(toggle_label)
        self.toggle.setImage_(
            A.NSImage.imageWithSystemSymbolName_accessibilityDescription_(
                "chevron.up" if self.expanded else "chevron.down", toggle_label
            )
        )
        self.update_primary()
        if self.expanded:
            self.log.scrollRangeToVisible_((self.log.textStorage().length(), 0))

    def pause(self):
        if self.mode == "status":
            self.update("paused", "Paused")
            self.command("pause")

    def clicked(self, name):
        if name == "expand":
            self.layout(not self.expanded)
            return
        if name == "pause":
            self.pause()
            return
        text = ""
        if name == "send":
            text = self.input.stringValue().strip()
            if not text:
                return
            self.input.setStringValue_("")
            self.update_primary()
        # Return keyboard ownership to the target app without activating our own app.
        if self.window.isKeyWindow():
            self.window.makeFirstResponder_(None)
            self.window.orderOut_(None)
            self.window.orderFrontRegardless()
        if name in ("send", "resume"):
            self.update("status", "Working...")
        self.command(name, text)

    def update(self, kind, text=""):
        if kind in ("new_reasoning", "new_reply"):
            self.live_range = None
            kind = kind.removeprefix("new_")
        if kind in ("idle", "paused", "user"):
            self.live_range = None
        if kind in ("user", "reasoning", "reply", "tool"):
            self.record(kind, text)
            return
        if kind == "error":
            self.record(kind, text)
        self.header.setStringValue_(text or "Ready")
        self.header.setToolTip_(text)
        tint = {"error": RED, "paused": AMBER}
        self.dot.setTextColor_(tint.get(kind, TEAL))
        if kind != self.mode:
            self.mode = kind
            self.layout(self.expanded or kind == "error")

    def record(self, kind, text):
        labels = {
            "user": ("You", TEAL),
            "reasoning": ("Thinking", MUTED),
            "reply": ("Assistant", GRAPHITE),
            "tool": ("Tool", MUTED),
            "error": ("Error", RED),
        }
        title, tint = labels[kind]
        storage = self.log.textStorage()
        # Align wrapped lines with the text beside the label.
        indent = 56
        style = A.NSMutableParagraphStyle.alloc().init()
        tab = A.NSTextTab.alloc().initWithTextAlignment_location_options_(
            A.NSTextAlignmentLeft, indent, {}
        )
        style.setTabStops_([tab])
        style.setHeadIndent_(indent)
        style.setParagraphSpacingBefore_(6)
        block = A.NSMutableAttributedString.alloc().init()
        secondary = kind in ("tool", "reasoning")
        for value, font, ink in (
            (title + "\t", A.NSFont.systemFontOfSize_weight_(11, A.NSFontWeightSemibold), tint),
            (
                text.rstrip("\n") + "\n",
                A.NSFont.systemFontOfSize_(12 if secondary else 13),
                MUTED if secondary else INK,
            ),
        ):
            block.appendAttributedString_(
                A.NSAttributedString.alloc().initWithString_attributes_(
                    value,
                    {
                        A.NSFontAttributeName: font,
                        A.NSForegroundColorAttributeName: ink,
                        A.NSParagraphStyleAttributeName: style,
                    },
                )
            )
        first_line = block.string().rangeOfString_("\n").location + 1
        if first_line < block.length():
            continuation = style.mutableCopy()
            continuation.setFirstLineHeadIndent_(indent)
            continuation.setParagraphSpacingBefore_(0)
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
