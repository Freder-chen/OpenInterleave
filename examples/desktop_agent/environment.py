"""Keep one conversation as the agent switches windows."""

import asyncio

from openinterleave import Environment, Event, ToolError, Wait

from . import native, tools


class DesktopEnvironment(Environment):
    def __init__(self, agent, cancelled, backend):
        self.agent = agent
        self.cancelled = cancelled
        self._input = asyncio.Lock()
        self.window = None
        self.frame = None
        super().__init__(
            tools=[
                tools.ListWindows(self),
                tools.LaunchApp(self),
                tools.SelectWindow(self),
                tools.Screenshot(self),
                *(tool(self) for tool in tools.INPUT_TOOLS),
                Wait(),
            ],
            interactive=True,
            compact_after_tokens=int(0.7 * backend.max_model_len),
        )

    def accept(self, command, text):
        if command == "pause":
            return self.pause()
        if command == "send":
            self.emit(Event("user", text))
        self.resume()

    def can_dispatch(self, events):
        return not self.cancelled.is_set() and super().can_dispatch(events)

    def submit(self, calls, session):
        actions = [name for name, _ in calls if name not in (tools.ListWindows.name, Wait.name)]
        if len(actions) > 1:
            raise ValueError("Only list_windows and wait can accompany an action.")
        if actions and isinstance(self.tools.get(actions[0]), tools.INPUT_TOOLS):
            # A queued capture may replace the frame before the action runs.
            if any(name == tools.Screenshot.name for name, _ in session.unreported_calls.values()):
                raise ToolError("Wait for the pending screenshot before acting.")
            images = session.current.images
            if not self.frame or not images or images[-1] != self.frame.image:
                raise ToolError("Call screenshot() and inspect the result before acting.")
        super().submit(calls, session)

    def on_idle(self):
        self.agent.update(self.cancelled, "ready")

    async def act(self, name, args):
        if name == tools.ListWindows.name:
            windows = native.list_windows(**args)
            return "\n".join(label for label, _ in windows.values()) or "No matching windows."

        # Stop can arrive from the panel thread during a native call.
        def check_stop():
            if self.cancelled.is_set():
                raise asyncio.CancelledError

        async with self._input:
            check_stop()
            if name in (tools.LaunchApp.name, tools.SelectWindow.name):
                if name == tools.LaunchApp.name:
                    target = await native.launch_app(args["name"].strip())
                    check_stop()
                else:
                    target = native.list_windows().get(args["window_id"])
                    if not target:
                        raise ToolError("Window unavailable. Use list_windows.")
                self.window = self.frame = None
                self.agent.update(self.cancelled, "window")
                if not target:
                    return "App opened without a visible window. Check list_windows."
                label, window = target
                await native.select_window(window, check_stop)
                self.window = window
                self.agent.update(self.cancelled, "window", label)
                return f"Selected {label}"

            if not self.window:
                raise ToolError("Select a window first.")
            if name == tools.Screenshot.name:
                self.frame = None
                frame = await native.capture(self.window)
                check_stop()
                if not frame:
                    self.window = None
                    self.agent.update(self.cancelled, "window")
                    raise ToolError("Window unavailable. Use list_windows.")
                self.frame = frame
                size = f"Window #{self.window['window_id']}: {frame.width} x {frame.height} pixels."
                return size, (frame.image,)

            if not self.frame:
                raise ToolError("Call screenshot() before acting.")
            frame, self.frame = self.frame, None
            await native.perform(self.window, frame, name, args, check_stop)
            return f"Sent {name} to window #{self.window['window_id']}."
