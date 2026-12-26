"""Queue user messages and tool results for one session."""

from __future__ import annotations

import asyncio
import heapq
from contextvars import ContextVar
from dataclasses import dataclass, replace
from itertools import count
from typing import Literal
from weakref import ref

from .tools import Tool

# Child tasks inherit the owner. Cancelled timeout handles must not keep it alive.
_tool_job: ContextVar[ref | None] = ContextVar("tool_job", default=None)


@dataclass(frozen=True)
class Event:
    role: Literal["user", "tool"]
    text: str
    call_id: str | None = None
    name: str | None = None
    status: Literal["ok", "timeout", "cancelled", "error"] = "ok"
    scheduled_at: int | None = None
    interrupted: bool = False

    def __post_init__(self):
        if not isinstance(self.text, str):
            raise TypeError("Expected a text event")
        if self.status not in ("ok", "timeout", "cancelled", "error"):
            raise ValueError("Unknown event status")
        if self.role == "user":
            if self.status != "ok":
                raise ValueError("Only tools can report failures")
            if not self.text.strip() or self.call_id is not None or self.name is not None:
                raise ValueError("A user event requires nonempty text and no tool fields")
        elif self.role != "tool" or not all(
            isinstance(item, str) and item.strip() for item in (self.call_id, self.name)
        ):
            raise ValueError("A tool result requires both call_id and name")


class Environment:
    """One session. Interactive sessions wait for input between turns until closed."""

    def __init__(self, tools=(), *, interactive: bool = False, timeout=15.0):
        self.tools = {t.function["name"]: t for t in tools}
        self.interactive = interactive
        self.timeout = timeout
        self._wake = asyncio.Event()
        self._queue: list[tuple[int, int, Event]] = []
        self._order = count()
        self._jobs: set[asyncio.Task[None]] = set()
        self._call_ids = count(1)
        self.action_retries = 0
        self.model_tokens = 0
        self.finish_reason: str | None = None

    @property
    def schemas(self):
        return [{"type": "function", "function": t.function} for t in self.tools.values()]

    def emit(self, event: Event, *, at: int | None = None):
        """Queue an event now or when the model reaches token count 'at'."""
        if self.finish_reason is not None:
            raise RuntimeError("Session closed")
        if not isinstance(event, Event):
            raise TypeError("Expected an Event")
        if at is not None:
            event = replace(event, scheduled_at=at)
        at = self.model_tokens if event.scheduled_at is None else event.scheduled_at
        if type(at) is not int or at < self.model_tokens:
            raise ValueError("Event position must be an integer at or after the current position")
        heapq.heappush(self._queue, (at, next(self._order), event))
        if at == self.model_tokens:
            self._wake.set()

    def user(self, text: str, *, at: int | None = None):
        self.emit(Event("user", text, scheduled_at=at))

    def poll(self, chunk: list[int] | None = None) -> list[Event]:
        """Pass each sampled chunk once. A plain poll only drains ready input."""
        if chunk:
            self.model_tokens += len(chunk)
        if self.finish_reason is not None:
            return []
        events = []
        while self._queue and self._queue[0][0] <= self.model_tokens:
            events.append(heapq.heappop(self._queue)[2])
        if any(event.role == "user" for event in events):
            self.action_retries = 0
        self._wake.clear()
        return events

    def decode_limit(self, chunk_size: int) -> int:
        """Stop at the next scheduled event, even inside a chunk."""
        if self.finish_reason is not None:
            return 0
        if not self._queue:
            return chunk_size
        return min(chunk_size, self._queue[0][0] - self.model_tokens)

    @property
    def tools_running(self) -> bool:
        return any(not job.done() for job in self._jobs)

    @property
    def pending(self) -> bool:
        """An idle session can wait for live input or an outstanding tool."""
        if self.finish_reason is not None:
            return False
        return self.interactive or self._wake.is_set() or self.tools_running

    async def wait(self):
        """Wait without consuming input. The next poll retrieves the full batch."""
        await self._wake.wait()

    def can_dispatch(self, events: list[Event]) -> bool:
        """Skip old tool calls when the user sends a new message."""
        return not any(event.role == "user" for event in events)

    def invalid_action(self, error: ValueError) -> Event:
        """Return the rejection to the model without replaying any prior calls."""
        self.action_retries += 1
        return Event(
            "tool",
            f"No tools ran for this reply ({error}). "
            "Fix the call format or arguments, or answer in plain text. "
            "Do not repeat earlier actions.",
            f"retry_{self.action_retries}",
            "invalid_action",
            "error",
        )

    def submit(self, calls: list[tuple[str, dict]]) -> list[str]:
        """Start validated calls in the background. Results arrive in completion order."""
        if self.finish_reason is not None:
            raise RuntimeError("Session closed")
        for name, arguments in calls:
            if name not in self.tools:
                raise ValueError(f"Unknown tool {name!r}. Available tools: {', '.join(self.tools)}")
            try:
                Tool.validate_arguments(self.tools[name].function, arguments)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{name}: {error}") from error

        ids = [f"call_{next(self._call_ids)}" for _ in calls]
        for call_id, (name, arguments) in zip(ids, calls, strict=True):
            job = asyncio.create_task(self._run_tool(self.tools[name], call_id, arguments))
            self._jobs.add(job)
            job.add_done_callback(self._jobs.discard)
        return ids

    async def _run_tool(self, tool: Tool, call_id: str, arguments: dict):
        async def invoke():
            # A sibling can close the session before wait_for starts this coroutine.
            if self.finish_reason is not None:
                raise asyncio.CancelledError
            return await tool.call(arguments)

        token = _tool_job.set(ref(asyncio.current_task()))
        status = "ok"
        try:
            result = await asyncio.wait_for(invoke(), self.timeout)
        except asyncio.TimeoutError:
            status, result = "timeout", "Tool timed out"
        except asyncio.CancelledError:
            if self.finish_reason is not None:
                raise
            status, result = "cancelled", "Tool cancelled"
        except Exception as error:  # noqa: BLE001 - report tool errors without exposing arguments
            status, result = "error", f"Tool failed: {type(error).__name__}"
        finally:
            _tool_job.reset(token)
        if self.finish_reason is not None:
            return
        self.emit(Event("tool", result, call_id, tool.function["name"], status))

    async def close(self, *, reason: str | None = None) -> None:
        """Wake waiters, release queued input and cancel live work."""
        owner = _tool_job.get()
        current = owner() if owner else None
        if self.finish_reason is None:
            self.finish_reason = reason or "closed"
            self._queue.clear()
            self._wake.set()
            for job in self._jobs - {current}:
                job.cancel()
        # Concurrent callers can wait for cleanup without cancelling each other's work.
        if self._jobs and current not in self._jobs:
            await asyncio.wait(self._jobs)
