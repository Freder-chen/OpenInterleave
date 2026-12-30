"""One conversation controls one user-selected window."""

import asyncio

from cua_driver import CuaDriver
from openinterleave import Environment, Event, ToolError, Wait

from . import native, tools


class DesktopEnvironment(Environment):
    def __init__(self, agent, cancelled, backend, window):
        self.agent = agent
        self.cancelled = cancelled
        self.window = window
        self.accepted = 0
        self.frame = None
        super().__init__(
            tools=[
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
        self.driver = CuaDriver.create(embedded=True)

    async def close(self, *, reason=None):
        await super().close(reason=reason)
        await self.driver.shutdown()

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
            raise ValueError("Use one action per screenshot.")
        super().submit(calls, session)

    def on_idle(self):
        self.frame = None
        self.agent.update(self, "ready")

    async def before_reply(self, events):
        if not any(
            e.role == "user"
            or (e.role == "tool" and e.name in self.tools and e.status != "running")
            for e in events
        ):
            return
        self.frame = await self.request(native.capture(self.driver, self.window))
        if self.frame is not None:
            events.append(
                Event(
                    "observation",
                    f"Selected window: {self.frame.width} x {self.frame.height} pixels.",
                    name="window",
                    images=(self.frame.image,),
                )
            )

    async def act(self, name, args):
        self.check()
        frame, self.frame = self.frame, None
        if frame is None:
            raise ToolError("The screenshot expired. Check the next screenshot.")
        self.agent.update(self, "tool", name)
        try:
            return await native.perform(self.driver, self.window, frame, name, args, self.check)
        except ToolError:
            raise
        except Exception:
            # The driver may already have delivered input. Never replay it automatically.
            self.agent.stop(
                self.cancelled, "Uncertain action result. Check the window before retrying."
            )
            raise asyncio.CancelledError from None
