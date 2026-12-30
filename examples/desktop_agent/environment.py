"""Keep one conversation as the agent switches windows."""

import asyncio
from functools import partial

from openinterleave import Environment, ToolError, Wait

from . import native, tools


class DesktopEnvironment(Environment):
    def __init__(self, agent, cancelled, backend):
        self.agent = agent
        self.cancelled = cancelled
        self._input = asyncio.Lock()
        self.window = None
        self.accepted = 0
        self.frame = None
        super().__init__(
            tools=[
                tools.ListWindows(self),
                tools.LaunchApp(self),
                tools.SelectWindow(self),
                tools.Screenshot(self),
                tools.Click(self),
                tools.Hover(self),
                tools.Drag(self),
                tools.Scroll(self),
                tools.TypeText(self),
                tools.PressKey(self),
                Wait(),
            ],
            interactive=True,
            compact_after_tokens=int(0.7 * backend.max_model_len),
        )

    def accept(self, command, text):
        if command == "pause":
            return self.pause()
        if command == "send":
            self.user(text)
        self.resume()

    def _poll(self):
        # The panel can request a pause before the worker handles its queued command.
        if self.agent.paused:
            self.pause()
            return []
        events = super()._poll()
        for event in events:
            if event.role == "user":
                self.accepted = min(self.accepted + 1, self.agent.sent)
                self.frame = None
        return events

    @property
    def active(self):
        # A new instruction supersedes replies that have not been dispatched.
        return not self.cancelled.is_set() and self.accepted == self.agent.sent

    def check(self, revision=None):
        if self.cancelled.is_set():
            raise asyncio.CancelledError
        if revision is not None and revision != self.agent.sent:
            raise ToolError("The task changed. Check the latest request.")

    def can_dispatch(self, events):
        return self.active and super().can_dispatch(events)

    def submit(self, calls, session):
        actions = [name for name, _ in calls if name not in ("list_windows", Wait.name)]
        if len(actions) > 1:
            raise ValueError("Only list_windows and wait can accompany an action.")
        if actions and actions[0] in ("click", "hover", "drag", "scroll", "type_text", "press_key"):
            # A queued capture may replace the frame before the action runs.
            if any(name == "screenshot" for name, _ in session.unreported_calls.values()):
                raise ToolError("Wait for the pending screenshot before acting.")
            images = session.current.images
            if not self.frame or not images or images[-1] != self.frame.image:
                raise ToolError("Call screenshot() and inspect the result before acting.")
        super().submit(calls, session)

    def on_idle(self):
        self.agent.update(self, "ready")

    async def act(self, name, args):
        if name == "list_windows":
            windows = native.list_windows(**args)
            return "\n".join(label for label, _ in windows.values()) or "No matching windows."

        # A newer instruction can be acknowledged while this action is waiting.
        check = partial(self.check, self.accepted)
        async with self._input:
            check()
            if name in ("launch_app", "select_window"):
                if name == "launch_app":
                    target = await native.launch_app(args["name"].strip())
                    check()
                else:
                    target = native.list_windows().get(args["window_id"])
                    if not target:
                        raise ToolError("Window unavailable. Use list_windows.")
                self.window = self.frame = None
                self.agent.update(self, "window")
                if not target:
                    return "App opened without a visible window. Check list_windows."
                label, window = target
                await native.select_window(window, check)
                self.window = window
                self.agent.update(self, "window", label)
                return f"Selected {label}"

            if not self.window:
                raise ToolError("Select a window first.")
            if name == "screenshot":
                self.frame = None
                frame = await native.capture(self.window)
                check()
                if not frame:
                    self.window = None
                    self.agent.update(self, "window")
                    raise ToolError("Window unavailable. Use list_windows.")
                self.frame = frame
                size = f"Window #{self.window['window_id']}: {frame.width} x {frame.height} pixels."
                self.observe("window", size, images=(frame.image,))
                return "Screenshot attached."

            if not self.frame:
                raise ToolError("Call screenshot() before acting.")
            frame, self.frame = self.frame, None
            await native.perform(self.window, frame, name, args, check)
            return f"Sent {name} to window #{self.window['window_id']}."
