"""Stream user messages, tool results and model tokens."""

from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass, field, replace

from .backend import VLLMBackend
from .context import Compactor
from .environment import Environment, Event
from .protocol.base import ModelProtocol


@dataclass
class Trajectory:
    """Append-only history. All offsets are absolute, including after compaction."""

    token_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    reply_start: int = 0
    context_start: int = 0
    # Accumulated text for the current reply. Token IDs remain the authoritative history.
    reply_text: str | None = field(default=None, repr=False)
    context_prefix: list[int] = field(default_factory=list, repr=False)
    call_count: int = 0
    unreported_call_ids: tuple[str, ...] = field(default=(), repr=False)

    @property
    def context(self) -> list[int]:
        """Use the original history until the first successful compaction."""
        if not self.context_start:
            return self.token_ids
        # Prepend the handoff in place instead of copying the tail twice.
        prompt = self.token_ids[self.context_start :]
        prompt[:0] = self.context_prefix
        return prompt


class Runtime:
    """Share the backend and protocol across independent sessions."""

    def __init__(self, backend: VLLMBackend, protocol: ModelProtocol) -> None:
        self.backend = backend
        self.protocol = protocol

    async def stream(
        self,
        env: Environment,
        trajectory: Trajectory,
        *,
        extra_body: dict | None = None,
    ) -> AsyncGenerator[Event | list[int], None]:
        """Yield accepted events and reply tokens. Only streamed replies advance the clock."""
        trajectory.finish_reason = trajectory.reply_text = None
        env.resume_call_ids(trajectory.call_count)
        previous_calls = trajectory.unreported_call_ids
        compactor = Compactor(self.backend, self.protocol, env, trajectory)
        idle = True
        chunk = None
        events = []
        try:
            while env.finish_reason is None:
                if not events:
                    events = await env.receive(idle=idle)
                elif env.paused:
                    events.extend(await env.receive() or ())
                if env.finish_reason is not None:
                    return
                if events is None:
                    trajectory.finish_reason = "stop" if chunk is not None else "no_input"
                    return

                if events:
                    trajectory.reply_text = None
                    if previous_calls:
                        # A new environment cannot deliver results from the previous one.
                        message = (
                            f"Stopped tracking {', '.join(previous_calls)} in the previous session. "
                            "Do not wait for these calls. Verify their effects before retrying."
                        )
                        events.insert(0, Event("observation", message, name="session"))
                        previous_calls = ()
                    if not idle:
                        i = next((i for i, e in enumerate(events) if e.role == "user"), 0)
                        events[i] = replace(events[i], interrupted=True)
                        if env.schemas and self.protocol.has_tool_call(
                            trajectory.token_ids, trajectory.reply_start
                        ):
                            message = "New input arrived. No tools ran for the preceding reply."
                            events.insert(
                                0,
                                Event("observation", message, name="dispatch", status="cancelled"),
                            )
                        idle = True
                    await compactor.add_events(events, extra_body=extra_body)
                    for event in events:
                        if env.finish_reason is not None:
                            return
                        yield event
                    events = await env.receive(boundary=False)
                    if events or env.finish_reason is not None:
                        continue

                threshold = env.compact_after_tokens
                prompt = compactor.start_reply(resume=not idle)
                if prompt is None:
                    trajectory.finish_reason = "length"
                    return
                idle = False
                resumed = len(trajectory.token_ids) > trajectory.reply_start
                request = self.backend.generate_tokens(prompt, extra_body=extra_body)
                async with aclosing(request):
                    while part := await env.request(anext(request), optional=True):
                        chunk, text, reason = part
                        # A streamed delta can span a scheduled input. Keep only the prefix.
                        limit = env.decode_limit()
                        if limit is not None and len(chunk) > limit:
                            chunk, text, reason = chunk[:limit], "", None
                        if chunk and chunk[-1] in self.protocol.stop_ids:
                            reason = "stop"

                        events = await env.receive(chunk, boundary=False)
                        compactor.add_tokens(chunk)
                        if trajectory.reply_text is not None:
                            trajectory.reply_text += text
                        needs_space = (
                            threshold and len(prompt) > threshold and reason in (None, "length")
                        )
                        if events or reason or needs_space:
                            break
                        yield chunk
                    else:
                        # Input arrived while waiting for the response or its next delta.
                        continue

                if env.finish_reason is not None:
                    return
                if reason == "stop":
                    if resumed:
                        # A stream boundary can split a multibyte character.
                        trajectory.reply_text = None
                    idle = await self._finish_reply(env, trajectory, events)
                    if env.finish_reason is not None:
                        return
                elif not needs_space:
                    trajectory.reply_text = None
                yield chunk

                if needs_space:
                    # Drain queued input only after the summary.
                    if env.finish_reason is None:
                        await compactor.compact(extra_body=extra_body)
                elif reason != "stop" and not events:
                    # Pick up input sent during close or yield.
                    events = await env.receive(boundary=False)
                    if not events:
                        trajectory.finish_reason = reason
                        return
        except Exception:
            trajectory.finish_reason = "error"
            raise
        finally:
            if not idle:
                trajectory.reply_text = None
            trajectory.call_count = env.call_count
            trajectory.finish_reason = env.finish_reason or trajectory.finish_reason or "cancelled"
            await env.close(reason=trajectory.finish_reason)

    async def _finish_reply(self, env, trajectory, events) -> bool:
        """Return whether to idle or process an interruption before dispatch."""
        tokens = trajectory.token_ids[trajectory.reply_start :]
        if not tokens or (len(tokens) == 1 and tokens[0] in self.protocol.stop_ids):
            trajectory.reply_text = None
        elif trajectory.reply_text is None and env.can_dispatch(events):
            trajectory.reply_text = await env.request(self.backend.detokenize(tokens))
        events.extend(await env.receive() or ())
        if not env.can_dispatch(events):
            trajectory.reply_text = None
            return not events
        if not env.schemas:
            return True
        reply = trajectory.reply_text or ""
        try:
            calls = self.protocol.calls(reply, tools=env.schemas, token_ids=tokens) if reply else []
            if not calls and env.needs_correction and not self.protocol.split_reply(reply)[1]:
                raise ValueError("The revised reply was empty")
            env.submit(calls)
            if calls:
                trajectory.call_count = env.call_count
                trajectory.unreported_call_ids = tuple(env.unreported_calls)
                # A tool request can end a one-shot session without a final answer.
                trajectory.reply_text = None
        except ValueError as error:
            events.append(env.invalid_action(error))
        return True
