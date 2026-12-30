"""Run independent tools concurrently and publish each result as it arrives."""

from __future__ import annotations

import asyncio
import json
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from weakref import ref

from .base import ToolError

if TYPE_CHECKING:
    from ..environment import Event

# A handler can close its own session, even from a child task.
_tool_job: ContextVar[ref | None] = ContextVar("tool_job", default=None)


@dataclass
class _Call:
    event: Event
    announced: bool = False


class ToolJobs:
    """Run one session's tools and publish their results."""

    def __init__(self, publish):
        self.publish = publish
        self.tasks: dict[asyncio.Task[tuple[str, str]], _Call] = {}

    def __len__(self):
        return len(self.tasks)

    @property
    def publishing(self) -> bool:
        """A handler finished but its result callback has not run yet."""
        return any(task.done() for task in self.tasks)

    def new_calls(self, calls):
        """Reuse earlier jobs but preserve repetitions in the same reply."""
        pending = {
            (call.event.name, call.event.text): call
            for task, call in self.tasks.items()
            if not task.done()
        }
        for tool, key in calls:
            if call := pending.get((tool.name, key)):
                call.announced = False
            else:
                yield tool, key

    def announce(self, events: list[Event]):
        """Report running calls when requested, skipping completed jobs."""
        for task, call in self.tasks.items():
            if not task.done() and not call.announced:
                call.announced = True
                events.append(replace(call.event, text=""))

    @property
    def current(self):
        owner = _tool_job.get()
        return owner() if owner else None

    def start(self, event, tool):
        job = asyncio.create_task(self._run_tool(event, tool))
        self.tasks[job] = _Call(event)
        job.add_done_callback(self._finish_tool)

    def cancel(self):
        """Cancel outstanding tools when the session closes."""
        owner = self.current
        for job in self.tasks:
            if job is not owner:
                job.cancel()

    async def join(self):
        """A tool closing its own session must not wait for itself."""
        if self.tasks and self.current not in self.tasks:
            await asyncio.wait(self.tasks)

    async def _run_tool(self, event: Event, tool):
        _tool_job.set(ref(asyncio.current_task()))
        try:
            result = await tool.call(json.loads(event.text))
            if not isinstance(result, str):
                raise ToolError("Tool.call must return text")
            return "ok", result
        except (asyncio.TimeoutError, TimeoutError):
            return "timeout", "Tool timed out"
        except ToolError as error:
            return "error", str(error)
        except Exception as error:  # noqa: BLE001 - report tool errors without exposing arguments
            return "error", f"Tool failed: {type(error).__name__}"

    def _finish_tool(self, job):
        call = self.tasks.pop(job)
        if job.cancelled():
            status, text = "cancelled", "Tool cancelled. Check for partial effects before retrying."
        else:
            status, text = job.result()
        self.publish(replace(call.event, status=status, text=text))
