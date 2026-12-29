"""Queue instructions, observations and tool results for one session."""

from __future__ import annotations

import asyncio
import heapq
import json
from collections.abc import AsyncIterable
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from itertools import count
from typing import Literal

from .tools import ToolJobs, Wait


@dataclass(frozen=True)
class Event:
    role: Literal["user", "tool", "observation"]
    text: str
    call_id: str | None = None
    name: str | None = None
    status: Literal["running", "ok", "timeout", "cancelled", "error"] = "ok"
    scheduled_at: int | None = None
    interrupted: bool = False

    def __post_init__(self):
        if not isinstance(self.text, str):
            raise TypeError("Expected a text event")
        if self.status not in ("ok", "timeout", "cancelled", "error") and not (
            self.role == "tool" and self.status == "running"
        ):
            raise ValueError("Unknown event status")
        if self.role == "user":
            if self.status != "ok":
                raise ValueError("A user instruction cannot report a tool or source failure")
            if not self.text.strip() or self.call_id is not None or self.name is not None:
                raise ValueError("A user event requires nonempty text and no tool fields")
        elif self.role == "observation":
            if not isinstance(self.name, str) or not self.name.strip() or self.call_id is not None:
                raise ValueError("An observation requires a source name and no call ID")
        elif self.role != "tool" or not all(
            isinstance(item, str) and item.strip() for item in (self.call_id, self.name)
        ):
            raise ValueError("A tool result requires both call_id and name")


class Environment:
    """One session. Interactive sessions wait for input between turns until closed."""

    def __init__(
        self,
        tools=(),
        *,
        interactive: bool = False,
        compact_after_tokens: int | None = None,
    ):
        if compact_after_tokens is not None and (
            type(compact_after_tokens) is not int or compact_after_tokens < 0
        ):
            raise ValueError("compact_after_tokens must be a nonnegative integer or None")
        self.tools = {tool.name: tool for tool in tools}
        self.schemas = [{"type": "function", "function": t.function} for t in self.tools.values()]
        self.interactive = interactive
        self.compact_after_tokens = compact_after_tokens
        self._wake = asyncio.Event()
        self._interrupted = False
        self._waiting = False
        self.paused = False
        self._queue: list[tuple[int, int, Event]] = []
        self._observations: dict[str, Event] = {}
        self._last_observed: dict[str, Event] = {}
        self._tasks: dict[asyncio.Task, Literal["required", "optional", "cancelled"]] = {}
        self._has_user = False
        self._order = count()
        self._jobs = ToolJobs(self._publish)
        # Retain each call until delivery, or until encoding if a summary may need it.
        self.unreported_calls: dict[str, Event] = {}
        self.call_count = 0
        self.action_retries = 0
        self.model_tokens = 0
        self.finish_reason: str | None = None

    def emit(self, event: Event, *, at: int | None = None):
        """Queue an event now or when the model reaches token count 'at'."""
        if self.finish_reason is not None:
            raise RuntimeError("Session closed")
        if not isinstance(event, Event):
            raise TypeError("Expected an Event")
        if event.status == "running":
            raise ValueError("Only ToolJobs can announce running tools")
        if at is not None:
            event = replace(event, scheduled_at=at)
        at = self.model_tokens if event.scheduled_at is None else event.scheduled_at
        if type(at) is not int or at < self.model_tokens:
            raise ValueError("Event position must be an integer at or after the current position")
        if event.role == "observation" and at == self.model_tokens:
            # A snapshot can inform a turn, but it cannot start one.
            self._observations[event.name] = event
            return
        heapq.heappush(self._queue, (at, next(self._order), event))
        if at == self.model_tokens:
            self._interrupt(actions=event.role == "user")

    def _interrupt(self, *, actions=True):
        """Interrupt the response stream. User updates also cancel actions."""
        self._interrupted = True
        self._wake.set()
        closing = self.finish_reason is not None
        if actions:
            self._jobs.cancel(closing=closing)
        for task, state in self._tasks.items():
            if state == "optional" or (closing and task is not asyncio.current_task()):
                self._cancel(task)

    def _cancel(self, task):
        if task in self._tasks and self._tasks[task] != "cancelled":
            self._tasks[task] = "cancelled"
            task.cancel()

    def user(self, text: str, *, at: int | None = None):
        self.emit(Event("user", text, scheduled_at=at))

    def observe(self, source: str, text: str):
        """Publish a snapshot. Observations are data and never start a session."""
        self.emit(Event("observation", text, name=source))

    def watch(self, source: str, snapshots: AsyncIterable[str]) -> asyncio.Task:
        """Feed an asynchronous source until it ends or the session closes."""
        if self.finish_reason is not None:
            raise RuntimeError("Session closed")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Expected a source name")

        async def consume():
            try:
                items = aiter(snapshots)
                async with AsyncExitStack() as stack:
                    if close := getattr(items, "aclose", None):
                        stack.push_async_callback(close)
                    async for text in items:
                        if self.finish_reason is not None:
                            break
                        self.observe(source, text)
                        await asyncio.sleep(0)
            except Exception as exc:  # noqa: BLE001 - keep the other sources running
                if self.finish_reason is None:
                    message = f"Source stopped ({type(exc).__name__})"
                    self.emit(Event("observation", message, name=source, status="error"))

        return self._start(consume(), name=f"watch:{source}")

    def _start(self, work, *, name=None, optional=False):
        task = asyncio.create_task(work, name=name)
        self._tasks[task] = "optional" if optional else "required"
        task.add_done_callback(self._tasks.pop)
        return task

    async def request(self, work, *, optional=False):
        """Discard interrupted stream reads. Finish encoding and compaction unless closed."""
        task = self._start(work, optional=optional)
        if self.finish_reason is not None or (optional and not self.can_generate):
            self._cancel(task)
        try:
            # A cancelled child is distinct from a cancelled stream consumer.
            await asyncio.wait((task,))
        except asyncio.CancelledError:
            self._cancel(task)
            await asyncio.gather(task, return_exceptions=True)
            raise
        if self.finish_reason is not None or (optional and not self.can_generate):
            if not task.cancelled():
                task.exception()  # Consume failures from a superseded request.
            return None
        return task.result()

    def pause(self):
        """Interrupt generation. Reads may finish while paused."""
        if self.finish_reason is None and not self.paused:
            self.paused = True
            self._interrupt()

    def resume(self):
        """Continue the same stream with any queued input."""
        if self.paused:
            self.paused = False
            self._wake.set()

    async def receive(
        self, chunk: list[int] | None = None, *, idle=False, boundary=True
    ) -> list[Event] | None:
        """Return ready input, or None when an idle one-shot session is done."""
        if chunk is None and (not boundary or self._jobs):
            # Let queued updates and ready tool results run before starting another request.
            await asyncio.sleep(0)
        while self.finish_reason is None:
            self._wake.clear()
            if self.paused or (chunk is None and self._jobs.publishing):
                await self._wake.wait()
                continue
            events = self._poll(chunk, boundary=boundary and not idle)
            if chunk is not None or events or (not idle and self.can_generate):
                return events
            if self.action_retries > 1 and not self.interactive:
                await self.close(reason="invalid_action")
                return []
            if not self.tools_running:
                if self._has_user:
                    self.on_idle()
                if not self.interactive:
                    return None
            await self._wake.wait()
        return []

    def on_idle(self):
        """Display the final answer before waiting for input or ending the session."""

    def _poll(self, chunk, *, boundary: bool) -> list[Event]:
        """Drain ready input in token order, preserving arrival order on ties."""
        previous = self.model_tokens
        if chunk is not None:
            self.model_tokens += len(chunk)
            if not boundary and (not self._queue or self._queue[0][0] > self.model_tokens):
                return []

        events = []
        while self._queue and self._queue[0][0] <= self.model_tokens:
            at, _, event = heapq.heappop(self._queue)
            if event.role == "observation":
                self._observations[event.name] = event
                boundary = True
                continue
            events.append(event)
            self._waiting = False
            if event.call_id and not self.compact_after_tokens:
                self.unreported_calls.pop(event.call_id, None)
            if event.role == "user":
                self._has_user = True
                self.action_retries = 0
                # Immediate updates already cancelled actions in emit().
                if at > previous:
                    self._jobs.cancel()
        self._interrupted = False
        if not self.can_generate:
            return events
        self._jobs.announce(events)
        # Coalesce snapshots until the model can act on them.
        if self._observations and self._has_user and (events or boundary):
            for name, event in self._observations.items():
                if self._last_observed.get(name) != event:
                    self._last_observed[name] = event
                    events.append(event)
            self._observations.clear()
        return events

    def decode_limit(self) -> int | None:
        """Tokens until the next scheduled input, or None for an unbounded stream."""
        return self._queue[0][0] - self.model_tokens if self._queue else None

    @property
    def can_generate(self) -> bool:
        return (
            self.finish_reason is None
            and not self.paused
            and not self._interrupted
            and not self._waiting
            and not self._jobs.cleanup
            and self.action_retries <= 1
        )

    @property
    def tools_running(self) -> bool:
        return bool(self._jobs)

    @property
    def needs_correction(self) -> bool:
        """An invalid call needs a replacement or an answer once all tools are done."""
        return self.action_retries == 1 and not self._jobs

    def pending_calls(self) -> list[Event]:
        """Include actions still running when another tool has returned."""
        return self._jobs.pending()

    def can_dispatch(self, events: list[Event]) -> bool:
        """New input or a changed snapshot invalidates the previous reply's actions."""
        return self.finish_reason is None and all(e.status == "running" for e in events)

    def invalid_action(self, error: ValueError) -> Event:
        """Allow one correction, then wait for a new user instruction."""
        self.action_retries += 1
        advice = (
            "Fix the call or answer in plain text. Do not repeat earlier actions."
            if self.action_retries == 1
            else "Correction failed. Stop until the user sends a new instruction."
        )
        return Event(
            "tool",
            f"No tools ran for this reply ({error}). {advice}",
            f"retry_{self.action_retries}",
            "invalid_action",
            "error",
        )

    def resume_call_ids(self, call_count: int) -> None:
        """Continue a trajectory without reusing IDs already issued by this environment."""
        self.call_count = max(self.call_count, call_count)

    def submit(self, calls: list[tuple[str, dict]]) -> list[str]:
        """Validate the whole reply before changing session state or starting tools."""
        if self.finish_reason is not None:
            raise RuntimeError("Session closed")
        if not calls:
            self.action_retries = 0
            return []
        pending = {(event.name, event.text) for event in self.pending_calls()}
        ready = []
        for name, arguments in calls:
            tool = self.tools.get(name)
            if tool is None:
                raise ValueError(f"Unknown tool {name!r}. Available tools: {', '.join(self.tools)}")
            try:
                tool.validate_arguments(arguments)
                key = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{name}: {error}") from error
            if self.paused and not tool.read_only:
                raise RuntimeError("Cannot start an action while paused")
            # Reuse in-flight calls. Only reads are deduplicated within a single reply.
            if (name, key) in pending:
                continue
            if tool.read_only:
                pending.add((name, key))
            ready.append((tool, key))

        ids = []
        for tool, key in ready:
            self.call_count += 1
            call_id = f"call_{self.call_count}"
            ids.append(call_id)
            if isinstance(tool, Wait):
                # Waiting is a session decision. It never produces its own result.
                self._waiting = True
            else:
                event = Event("tool", key, call_id, tool.name, "running")
                self.unreported_calls[call_id] = event
                self._jobs.start(event, tool)
        self.action_retries = 0
        return ids

    def _publish(self, event):
        if self.finish_reason is None:
            self.emit(event)

    async def close(self, *, reason: str | None = None) -> None:
        """Wake waiters, release queued input and cancel live work."""
        if self.finish_reason is None:
            self.finish_reason = reason or "closed"
            self._queue.clear()
            self._observations.clear()
            self._last_observed.clear()
            self.unreported_calls.clear()
            self.paused = False
            self._interrupt()
        if asyncio.current_task() not in self._tasks:
            await self._jobs.join()
            if self._tasks:
                await asyncio.wait(self._tasks)
