"""Queue instructions, observations and tool results for one session."""

from __future__ import annotations

import asyncio
import heapq
import json
from collections.abc import AsyncIterable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from itertools import count
from typing import TYPE_CHECKING, Literal

from .tools import ToolJobs, Wait

if TYPE_CHECKING:
    from .context import Session


@dataclass(frozen=True)
class Event:
    role: Literal["user", "tool", "observation"]
    text: str
    call_id: str | None = None
    name: str | None = None
    status: Literal["running", "ok", "timeout", "cancelled", "error"] = "ok"
    scheduled_at: int | None = None
    interrupted: bool = False
    # Image URLs or data URLs, in the order described by the observation.
    images: tuple[str, ...] = field(default=(), repr=False)

    def __post_init__(self):
        if not isinstance(self.text, str):
            raise TypeError("Expected event text")
        if self.images and self.role != "observation":
            raise ValueError("Only observations can attach images")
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
        self._waiting = False
        self.paused = False
        self._queue: list[tuple[int, int, Event]] = []
        self._observations: dict[str, Event] = {}
        self._last_observed: dict[str, tuple[str, str, int]] = {}
        self._tasks: dict[asyncio.Task, Literal["required", "optional", "cancelled"]] = {}
        self._has_user = False
        self._order = count()
        self._jobs = ToolJobs(self._publish)
        self._action_retries = 0
        self.model_tokens = 0
        self.close_reason: str | None = None

    def emit(self, event: Event, *, at: int | None = None):
        """Queue an event now or when the model reaches token count 'at'."""
        if self.close_reason:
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
        if event.role == "observation" and event.name and at == self.model_tokens:
            self._observations[event.name] = event
            return
        heapq.heappush(self._queue, (at, next(self._order), event))
        if at == self.model_tokens:
            self._interrupt()

    def _interrupt(self):
        """Interrupt generation without cancelling submitted tools."""
        self._wake.set()
        for task, state in self._tasks.items():
            if state == "optional" or (self.close_reason and task is not asyncio.current_task()):
                self._cancel(task)

    def _cancel(self, task):
        if task in self._tasks and self._tasks[task] != "cancelled":
            self._tasks[task] = "cancelled"
            task.cancel()

    def user(self, text: str, *, at: int | None = None):
        self.emit(Event("user", text, scheduled_at=at))

    def observe(self, source: str, text: str, *, images: tuple[str, ...] = ()):
        """Keep the latest snapshot for the next user message or tool result."""
        self.emit(Event("observation", text, name=source, images=images))

    def watch(self, source: str, snapshots: AsyncIterable[str]) -> asyncio.Task:
        """Feed an asynchronous source until it ends or the session closes."""
        if self.close_reason:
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
                        if self.close_reason:
                            break
                        self.observe(source, text)
                        await asyncio.sleep(0)
            except Exception as exc:  # noqa: BLE001 - keep the other sources running
                if not self.close_reason:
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
        if self.close_reason or (optional and not self.can_generate):
            self._cancel(task)
        try:
            # A cancelled child is distinct from a cancelled stream consumer.
            await asyncio.wait((task,))
        except asyncio.CancelledError:
            self._cancel(task)
            await asyncio.gather(task, return_exceptions=True)
            raise
        if self.close_reason or (optional and not self.can_generate):
            if not task.cancelled():
                task.exception()  # Consume failures from a superseded request.
            return None
        return task.result()

    def pause(self):
        """Pause generation and queue results from running tools."""
        if not self.close_reason and not self.paused:
            self.paused = True
            self._interrupt()

    def resume(self):
        """Continue the same stream with any queued input."""
        if self.paused:
            self.paused = False
            self._wake.set()

    def advance(self, count: int) -> tuple[int, list[Event]]:
        """Only cut a chunk when an event is actually delivered."""
        if self.paused or self.close_reason:
            return 0, []
        start = self.model_tokens
        while self._queue and self._queue[0][0] <= start + count:
            self.model_tokens = self._queue[0][0]
            if events := self._poll():
                return self.model_tokens - start, events
        self.model_tokens = start + count
        return count, []

    async def receive(self, *, idle=False) -> list[Event] | None:
        """Return ready input, or None when an idle one-shot session is done."""
        # Give queued updates and completed tools a chance to publish.
        await asyncio.sleep(0)
        while not self.close_reason:
            self._wake.clear()
            if self.paused or self._jobs.publishing:
                await self._wake.wait()
                continue
            events = self._poll()
            if events or (not idle and self.can_generate):
                return events
            if self._action_retries > 1 and not self.interactive:
                await self.close(reason="invalid_action")
                return []
            if not self.tools_running:
                if self._has_user:
                    self.on_idle()
                if not self.interactive and not self._wake.is_set():
                    return None
            await self._wake.wait()
        return []

    async def before_reply(self, events: list[Event]) -> None:
        """Append any observations that must be sampled just before generation."""

    def on_idle(self):
        """Display the final answer before waiting for input or ending the session."""

    @property
    def input_ready(self) -> bool:
        return bool(self._queue and self._queue[0][0] <= self.model_tokens)

    def _poll(self) -> list[Event]:
        """Drain ready input in token order, preserving arrival order on ties."""
        events = []
        while self.input_ready:
            _, _, event = heapq.heappop(self._queue)
            if event.role == "observation" and event.name:
                self._observations[event.name] = event
                continue
            events.append(event)
            self._waiting = False
            if event.role == "user":
                self._has_user = True
                self._action_retries = 0
        if not self.can_generate:
            return events
        has_input = bool(events)
        self._jobs.announce(events)
        # Only explicitly scheduled snapshots can interrupt a reply on their own.
        if not self._has_user or not self._observations:
            return events
        for name, event in tuple(self._observations.items()):
            if not has_input and event.scheduled_at != self.model_tokens:
                continue
            del self._observations[name]
            # Compare content without keeping image payloads in the cache.
            key = (event.status, event.text, hash(tuple(event.images)))
            if self._last_observed.get(name) != key:
                self._last_observed[name] = key
                events.append(event)
        return events

    @property
    def can_generate(self) -> bool:
        return (
            not self.close_reason
            and not self.paused
            and not self._wake.is_set()
            and not self._waiting
            and self._action_retries <= 1
        )

    @property
    def tools_running(self) -> bool:
        return bool(self._jobs)

    @property
    def needs_correction(self) -> bool:
        """An invalid call needs a replacement or an answer once all tools are done."""
        return self._action_retries == 1 and not self._jobs

    def can_dispatch(self, events: list[Event]) -> bool:
        """Discard unsubmitted calls if the reply was superseded."""
        return not self.close_reason and all(e.status == "running" for e in events)

    def invalid_action(self, error: ValueError) -> Event:
        """Allow one correction, then wait for a new user instruction."""
        self._action_retries += 1
        advice = (
            "Fix the call or answer in plain text. Do not repeat earlier actions."
            if self._action_retries == 1
            else "Correction failed. Stop until the user sends a new instruction."
        )
        return Event(
            "tool",
            f"No tools ran for this reply ({error}). {advice}",
            f"retry_{self._action_retries}",
            "invalid_action",
            "error",
        )

    def submit(self, calls: list[tuple[str, dict]], session: Session) -> None:
        """Validate the whole reply before changing session state or starting tools."""
        if self.close_reason:
            raise RuntimeError("Session closed")
        validated = []
        for name, arguments in calls:
            tool = self.tools.get(name)
            if tool is None:
                raise ValueError(f"Unknown tool {name!r}. Available tools: {', '.join(self.tools)}")
            try:
                tool.validate_arguments(arguments)
                key = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{name}: {error}") from error
            validated.append((tool, key))

        for tool, key in self._jobs.new_calls(validated):
            session.call_count += 1
            if isinstance(tool, Wait):
                self._waiting = True
                continue
            call_id = f"call_{session.call_count}"
            event = Event("tool", key, call_id, tool.name, "running")
            session.unreported_calls[call_id] = tool.name, key
            self._jobs.start(event, tool)
        self._action_retries = 0

    def _publish(self, event):
        if not self.close_reason:
            self.emit(event)

    async def close(self, *, reason: str | None = None) -> None:
        """Wake waiters, release queued input and cancel live work."""
        if not self.close_reason:
            self.close_reason = reason or "closed"
            self._queue.clear()
            self._observations.clear()
            self._last_observed.clear()
            self.paused = False
            self._jobs.cancel()
            self._interrupt()
        if asyncio.current_task() not in self._tasks:
            await self._jobs.join()
            if self._tasks:
                await asyncio.wait(self._tasks)
