"""Stream user messages, tool results and model tokens."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass, field, replace

from .backend import OpenAICompletionsBackend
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

    @property
    def context(self) -> list[int]:
        return self.token_ids[self.context_start :] if self.context_start else self.token_ids


class Runtime:
    """Share the backend and protocol across independent sessions."""

    def __init__(self, backend: OpenAICompletionsBackend, protocol: ModelProtocol) -> None:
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
        history = trajectory.token_ids
        compactor = Compactor(self.backend, self.protocol, env)
        decoding = False
        events = []
        chunk = None
        try:
            while env.finish_reason is None:
                if not events:
                    events = await env.receive(idle=not decoding)
                elif env.paused:
                    events.extend(await env.receive() or ())
                if env.finish_reason is not None:
                    return
                if events is None:
                    trajectory.finish_reason = "stop" if chunk is not None else "no_input"
                    return

                if events:
                    trajectory.reply_text = ""
                    start = len(history)
                    ids = await env.request(
                        self.protocol.encode(self.backend, history, events, env.schemas)
                    )
                    if ids is None:
                        return
                    history.extend(ids)
                    if decoding:
                        i = next((i for i, e in enumerate(events) if e.role == "user"), 0)
                        events[i] = replace(events[i], interrupted=True)
                        decoding = False
                    for event in events:
                        if env.finish_reason is not None:
                            return
                        yield event
                    await asyncio.sleep(0)
                    # Input can arrive during encoding, delivery or compaction.
                    refresh = await compactor.compact(
                        trajectory, events, start, extra_body=extra_body
                    )
                    events = await env.receive(boundary=refresh)
                    if events or env.finish_reason is not None:
                        continue
                    history.extend(self.protocol.start_reply(history))
                    trajectory.reply_start = len(history)
                elif len(history) > trajectory.reply_start:
                    # A bare resume continues the same reply across two decoder states.
                    trajectory.reply_text = None

                decoding = True
                request = self.backend.generate_tokens(
                    trajectory.context, max_tokens=env.decode_limit(), extra_body=extra_body
                )
                async with aclosing(request):
                    while part := await env.request(anext(request), optional=True):
                        chunk, text, reason = part
                        # An input scheduled during this read can split the returned delta.
                        limit = env.decode_limit()
                        if limit is not None and len(chunk) > limit:
                            chunk, text, reason = chunk[:limit], "", None
                        elif len(chunk) == limit and reason == "length":
                            reason = None
                        if chunk and chunk[-1] in self.protocol.stop_ids:
                            reason = "stop"

                        events = await env.receive(chunk, boundary=reason == "stop")
                        if env.finish_reason is not None:
                            return
                        history.extend(chunk)
                        if trajectory.reply_text is not None:
                            trajectory.reply_text += text
                        if events or reason or len(chunk) == limit:
                            break
                        yield chunk
                    else:
                        # Input arrived while waiting for the response or its next delta.
                        continue

                if reason == "stop":
                    decoding = False
                    await self._finish_reply(env, trajectory, events)
                elif events:
                    trajectory.reply_text = None
                else:
                    # The server reached its own limit. Never dispatch a truncated tool call.
                    trajectory.finish_reason = reason
                if env.finish_reason is not None:
                    return
                yield chunk
                if trajectory.finish_reason:
                    return
        except Exception:
            trajectory.finish_reason = "error"
            raise
        finally:
            if decoding:
                trajectory.reply_text = None
            trajectory.finish_reason = env.finish_reason or trajectory.finish_reason or "cancelled"
            await env.close(reason=trajectory.finish_reason)

    async def _finish_reply(self, env, trajectory, events) -> None:
        """Only a complete, current reply can dispatch tools."""
        tokens = trajectory.token_ids[trajectory.reply_start :]
        if not tokens or (len(tokens) == 1 and tokens[0] in self.protocol.stop_ids):
            trajectory.reply_text = None
        elif trajectory.reply_text is None and env.can_dispatch(events):
            trajectory.reply_text = await env.request(self.backend.detokenize(tokens))
        events.extend(await env.receive() or ())
        if not env.can_dispatch(events):
            trajectory.reply_text = None
            return
        if not env.schemas:
            return
        reply = trajectory.reply_text or ""
        try:
            calls = self.protocol.calls(reply, tools=env.schemas, token_ids=tokens) if reply else []
            if not calls and env.action_retries and not self.protocol.split_reply(reply)[1]:
                if events or env.tools_running:
                    return
                raise ValueError("The revised reply was empty")
            env.submit(calls)
            if calls:
                # A tool request can end a one-shot session without a final answer.
                trajectory.reply_text = None
        except ValueError as error:
            events.append(env.invalid_action(error))
