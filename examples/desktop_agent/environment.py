"""Keep one conversation as the agent switches windows."""

import asyncio
from functools import partial

from openinterleave import Environment, Event, ToolError, Wait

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

    def acknowledge(self):
        if self.accepted < self.agent.sent:
            self.accepted += 1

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
        return not self.agent.paused and self.active and super().can_dispatch(events)

    def submit(self, calls, session):
        if sum(name not in ("list_windows", Wait.name) for name, _ in calls) > 1:
            raise ValueError("Only list_windows and wait can accompany an action.")
        super().submit(calls, session)

    def on_idle(self):
        self.frame = None
        self.agent.update(self, "ready")

    async def before_reply(self, events):
        # Deliver corrections immediately. The action result will trigger a fresh capture.
        window = self.window
        if not window or self._input.locked():
            return
        if not any(
            e.role == "user"
            or e.interrupted
            or (e.role == "tool" and e.status != "running" and e.name != "list_windows")
            for e in events
        ):
            return
        self.frame = None
        try:
            frame = await self.request(native.capture(window))
            if self.close_reason or self.window is not window:
                return
            if not frame:
                self.window = None
                self.agent.update(self, "window")
                raise ToolError("Window unavailable. Use list_windows.")
        except ToolError as error:
            events.append(Event("observation", str(error), name="window", status="error"))
            return
        self.frame = frame
        size = f"Window #{window['window_id']}: {frame.width} x {frame.height} pixels."
        events.append(Event("observation", size, name="window", images=(frame.image,)))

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

            if not self.frame:
                raise ToolError("Select a window or wait for its latest screenshot.")
            frame, self.frame = self.frame, None
            await native.perform(self.window, frame, name, args, check)
            # Let the app process the input before sampling its window.
            await asyncio.sleep(0.12)
            return f"Sent {name} to window #{self.window['window_id']}."
