"""Stream user messages, tool results and model tokens."""

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field, replace

from .backend import OpenAICompletionsBackend
from .environment import Environment, Event
from .protocol.base import ModelProtocol


@dataclass
class Trajectory:
    token_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    # A new assistant reply can begin before any tool result arrives.
    reply_start: int = 0


class Runtime:
    """Share the backend and protocol across independent sessions."""

    def __init__(
        self,
        backend: OpenAICompletionsBackend,
        protocol: ModelProtocol,
        *,
        chunk_size: int = 1,
    ) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.backend = backend
        self.protocol = protocol
        self.chunk_size = chunk_size

    async def stream(
        self,
        env: Environment,
        trajectory: Trajectory,
        *,
        extra_body: dict | None = None,
    ) -> AsyncGenerator[Event | list[int], None]:
        """Yield accepted events and new model tokens. Only model tokens advance the clock."""
        trajectory.finish_reason = None
        history = trajectory.token_ids
        # None means idle. The end of the history marks the start of a new reply.
        reply_start = None
        resume = False
        try:
            while True:
                events = env.poll()
                if env.finish_reason is not None:
                    return

                # Start another reply if no input arrived after the tool calls.
                if resume and not events:
                    history.extend(
                        await self.protocol.encode(self.backend, history, [], env.schemas)
                    )
                    reply_start = len(history)
                    resume = False

                chunk = None
                if reply_start is not None and not events:
                    if reply_start == len(history):
                        history.extend(self.protocol.assistant_header)
                        reply_start = len(history)
                        trajectory.reply_start = reply_start
                    chunk, stopped = await self.backend.generate_tokens(
                        history, max_tokens=env.decode_limit(self.chunk_size), extra_body=extra_body
                    )
                    if not chunk and not stopped:
                        raise ValueError("Empty output without a natural stop")
                    history.extend(chunk)
                    events = env.poll(chunk)
                    if stopped or chunk[-1] in self.protocol.stop_ids:
                        resume = await self._dispatch(env, trajectory, events)
                        reply_start = None
                        if not (events or resume or env.pending):
                            trajectory.finish_reason = (
                                env.finish_reason or trajectory.finish_reason or "stop"
                            )

                interrupt = None
                if events and reply_start is not None and reply_start < len(history):
                    interrupt = next((i for i, e in enumerate(events) if e.role == "user"), 0)
                try:
                    if chunk is not None:
                        yield chunk
                finally:
                    # Keep accepted input if the caller stops reading the stream.
                    if events and env.finish_reason is None:
                        ids = await self.protocol.encode(self.backend, history, events, env.schemas)
                        if env.finish_reason is None:
                            history.extend(ids)
                            reply_start = len(history)
                            resume = False

                if env.finish_reason is not None or trajectory.finish_reason is not None:
                    return
                for i, event in enumerate(events):
                    yield replace(event, interrupted=i == interrupt)

                if reply_start is not None or resume:
                    await asyncio.sleep(0)  # Give input producers a turn between requests.
                elif env.pending:
                    await env.wait()
                else:
                    trajectory.finish_reason = "no_input"
                    return
        except Exception:
            trajectory.finish_reason = "error"
            raise
        finally:
            trajectory.finish_reason = env.finish_reason or trajectory.finish_reason or "cancelled"
            await env.close(reason=trajectory.finish_reason)

    async def _dispatch(
        self, env: Environment, trajectory: Trajectory, events: list[Event]
    ) -> bool:
        """Start valid tool calls and keep generating while they run."""

        def superseded():
            return env.finish_reason is not None or not env.can_dispatch(events)

        if superseded() or not env.schemas:
            return False
        tokens = trajectory.token_ids[trajectory.reply_start :]
        if not tokens or (len(tokens) == 1 and tokens[0] in self.protocol.stop_ids):
            if env.action_retries and not events and not env.tools_running:
                events.append(env.invalid_action(ValueError("The revised reply was empty")))
            return False
        try:
            reply = await self.backend.detokenize(tokens)
        except Exception:
            events.extend(env.poll())
            if superseded():
                return False
            raise

        # Input can also arrive during detokenization.
        events.extend(env.poll())
        if superseded():
            return False
        try:
            calls = self.protocol.calls(reply, tools=env.schemas, token_ids=tokens)
            if not calls and env.action_retries and not self.protocol.visible_text(reply):
                if events or env.tools_running:
                    return False
                raise ValueError("The revised reply was empty")
            submitted = env.submit(calls) if calls else []
        except ValueError as error:
            events.append(env.invalid_action(error))
            return False
        env.action_retries = 0
        return bool(submitted)
