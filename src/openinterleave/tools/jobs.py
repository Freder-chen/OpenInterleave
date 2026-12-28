"""Run independent tools concurrently and publish each result as it arrives."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal
from weakref import ref

from .base import ToolError

if TYPE_CHECKING:
    from ..environment import Event

# A handler can close its own session, even from a child task.
_tool_job: ContextVar[ref | None] = ContextVar("tool_job", default=None)


@dataclass
class _Call:
    event: Event
    read_only: bool
    phase: Literal["pending", "announced", "acting"] = "pending"


class ToolJobs:
    """Run one session's tools and publish their results."""

    def __init__(self, publish):
        self.publish = publish
        self.tasks: dict[asyncio.Task[tuple[str, str]], _Call] = {}
        self.cleanup: set[asyncio.Task] = set()

    def __len__(self):
        return len(self.tasks)

    @property
    def publishing(self) -> bool:
        """A handler finished but its result callback has not run yet."""
        return any(task.done() for task in self.tasks)

    def pending(self, *, reads_only=False, announce=False):
        """List live calls. Announce each read once, without its arguments."""
        for task, call in self.tasks.items():
            if task.done() or ((reads_only or announce) and not call.read_only):
                continue
            if not announce:
                yield call.event
            elif call.phase == "pending":
                call.phase = "announced"
                yield replace(call.event, text="")

    @property
    def current(self):
        owner = _tool_job.get()
        return owner() if owner else None

    def start(self, event, tool, arguments):
        call = _Call(event, tool.read_only)
        job = asyncio.create_task(self._run_tool(call, tool, arguments))
        self.tasks[job] = call
        job.add_done_callback(self._finish_tool)

    def cancel(self, *, closing=False):
        """Updates cancel actions. Only closing the session cancels reads."""
        for job, call in self.tasks.items():
            if job in self.cleanup or (call.read_only and not closing):
                continue
            if closing and job is self.current:
                continue
            if job.cancel() and call.phase == "acting":
                self.cleanup.add(job)

    async def join(self):
        """A tool closing its own session must not wait for itself."""
        if self.tasks and self.current not in self.tasks:
            await asyncio.wait(self.tasks)

    async def _run_tool(self, call: _Call, tool, arguments: dict):
        _tool_job.set(ref(asyncio.current_task()))
        if not tool.read_only:
            # Only an interrupted action's cleanup can delay a new action.
            if self.cleanup:
                await asyncio.wait(self.cleanup)
            call.phase = "acting"
        try:
            result = await tool.call(arguments, context=self)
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
        if job not in self.cleanup and not job.cancelled():
            status, text = job.result()
        else:
            self.cleanup.discard(job)
            status, text = "cancelled", "Tool cancelled"
            if call.phase == "acting":
                text = "Action interrupted. Check for partial effects before continuing."
        self.publish(replace(call.event, status=status, text=text))
