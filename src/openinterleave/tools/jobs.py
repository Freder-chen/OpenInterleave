"""Run independent tools concurrently and publish each result as it arrives."""

from __future__ import annotations

import asyncio
import json
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING
from weakref import ref

from .base import ToolError

if TYPE_CHECKING:
    from ..environment import Event

# A handler can close its own session, even from a child task.
_tool_job: ContextVar[ref | None] = ContextVar("tool_job", default=None)


class ToolJobs:
    """Run one session's tools and publish their results."""

    def __init__(self, publish):
        self.publish = publish
        # Keep the running event only until the model has seen it.
        self.tasks: dict[asyncio.Task[None], Event | None] = {}

    def __len__(self):
        return sum(not job.done() for job in self.tasks)

    def announce(self, events: list[Event]):
        """Report running calls when requested, skipping completed jobs."""
        for task, event in self.tasks.items():
            if event is not None and not task.done():
                events.append(replace(event, text=""))
                self.tasks[task] = None

    @property
    def current(self):
        owner = _tool_job.get()
        return owner() if owner else None

    def start(self, event, tool):
        job = asyncio.create_task(self._run_tool(event, tool))
        self.tasks[job] = event
        job.add_done_callback(self.tasks.pop)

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
            value = await tool.call(json.loads(event.text))
            text, images = value if isinstance(value, tuple) else (value, ())
            if not isinstance(images, tuple) or not all(isinstance(url, str) for url in images):
                raise ToolError("Expected a tuple of image URLs")
            result = replace(event, status="ok", text=text, images=images)
        except asyncio.CancelledError:
            text = "Tool cancelled. Check for partial effects before retrying."
            result = replace(event, status="cancelled", text=text)
        except (asyncio.TimeoutError, TimeoutError):
            result = replace(event, status="timeout", text="Tool timed out")
        except ToolError as error:
            result = replace(event, status="error", text=str(error))
        except Exception as error:  # noqa: BLE001 - report tool errors without exposing arguments
            result = replace(event, status="error", text=f"Tool failed: {type(error).__name__}")

        # Publish before the task finishes so the environment can never miss a result.
        self.publish(result)
