"""Keep one conversation as the agent switches windows."""

import asyncio

from openinterleave import Environment, Event, ToolError, Wait

from . import native, tools


class DesktopEnvironment(Environment):
    def __init__(self, agent, cancelled, backend, call_driver):
        self.agent = agent
        self.cancelled = cancelled
        self.call_driver = call_driver
        self.window = None
        self.windows = {}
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
            self.pause()
            return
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

    def check(self):
        if self.cancelled.is_set():
            raise asyncio.CancelledError

    def can_dispatch(self, events):
        return not self.agent.paused and self.active and super().can_dispatch(events)

    def submit(self, calls, session):
        if sum(name != Wait.name for name, _ in calls) > 1:
            raise ValueError("Use one desktop tool at a time, optionally with wait().")
        super().submit(calls, session)

    def on_idle(self):
        self.frame = None
        self.agent.update(self, "ready")

    async def before_reply(self, events):
        window = self.window
        if not window or not any(
            e.role == "user"
            or (e.role == "tool" and e.name in self.tools and e.status != "running")
            for e in events
        ):
            return
        try:
            frame = await self.request(native.capture(self.call_driver, window))
        except ToolError as error:
            if self.window is window:
                self.window = self.frame = None
                self.windows.pop(window["window_id"], None)
                self.agent.update(self, "window")
                events.append(Event("observation", str(error), name="window", status="error"))
            return
        if frame is not None and self.window is window:
            self.frame = frame
            events.append(
                Event(
                    "observation",
                    f"Window #{window['window_id']}: {frame.width} x {frame.height} pixels.",
                    name="window",
                    images=(frame.image,),
                )
            )

    async def act(self, name, args):
        self.check()
        self.agent.update(self, "tool", name)
        if name in ("list_windows", "launch_app"):
            windows = await native.app_windows(self.call_driver, name, args)
            if windows is None:
                self.pause()
                self.agent.update(self, "paused", "App took focus. Resume when ready.")
                raise ToolError(
                    "The app took focus during launch. Verify its windows before acting."
                )
            self.windows.update(windows)
            if not windows:
                if name == "launch_app":
                    return "Launch requested. Use list_windows to check when the window is ready."
                return "No matching windows on this desktop."
            return "\n".join(label for label, _ in windows.values())
        if name == "select_window":
            target = self.windows.get(args["window_id"])
            if not target or not self.active:
                raise ToolError("Choose a current window ID from list_windows.")
            label, window = target
            # Reselecting the same ID must also invalidate an in-flight screenshot.
            self.window, self.frame = window.copy(), None
            self.agent.update(self, "window", label)
            return f"Selected {label}"

        window = self.window
        if not window:
            raise ToolError("Use list_windows and select_window before sending input.")
        frame, self.frame = self.frame, None
        if frame is None:
            raise ToolError("The screenshot expired. Check the next screenshot.")

        def check_window():
            self.check()
            if self.window is not window:
                raise ToolError("The target changed. Use the latest screenshot.")

        try:
            return await native.perform(self.call_driver, window, frame, name, args, check_window)
        except ToolError:
            raise
        except Exception:
            # The driver may already have delivered input. Never replay it automatically.
            self.agent.stop(
                self.cancelled, "Uncertain action result. Check the window before retrying."
            )
            raise asyncio.CancelledError from None
