"""Stream user messages, tool results and model tokens."""

from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import replace

from .backend import VLLMBackend
from .context import Compactor, Session
from .environment import Environment, Event
from .protocol.base import ModelProtocol


class Runtime:
    """Run one conversation. Independent runtimes can share a backend and protocol."""

    def __init__(self, backend: VLLMBackend, protocol: ModelProtocol, env: Environment) -> None:
        self.backend = backend
        self.protocol = protocol
        self.env = env
        self.session = Session()
        self.compactor = Compactor(backend, protocol, env)
        self.reply_text: str | None = None
        self.tool_calls: list[tuple[str, dict]] = []

    @property
    def finish_reason(self) -> str | None:
        return self.env.close_reason

    async def stream(
        self, *, extra_body: dict | None = None
    ) -> AsyncGenerator[Event | list[int], None]:
        """Yield events and tokens once. The final chunk exposes any submitted tool_calls."""
        current = self.session.current
        reply_start = None
        outcome = "cancelled"
        try:
            # Wait for the first user message.
            events = await self.env.receive(idle=True)
            if not events:
                outcome = "stop"
                return

            while not self.env.close_reason:
                # Apply queued input before starting or resuming a reply.
                if self.env.paused or (not events and reply_start is not None):
                    events.extend(await self.env.receive())
                if events:
                    # An interruption needs at least one accepted token.
                    if reply_start is not None and len(current.token_ids) > reply_start:
                        index = next((i for i, e in enumerate(events) if e.role == "user"), 0)
                        events[index] = replace(events[index], interrupted=True)
                    reply_start = None
                    self.reply_text = None
                    await self.env.request(self._add_events(events, extra_body=extra_body))
                    for event in events:
                        if self.env.close_reason:
                            return
                        yield event
                    events = await self.env.receive()
                    if events or self.env.close_reason:
                        continue

                # Only a new reply needs an assistant header.
                current = self.session.current
                if reply_start is None:
                    if (
                        current.context_size + len(self.protocol.assistant_header)
                        >= self.backend.max_model_len
                    ):
                        outcome = "length"
                        return
                    current.token_ids.extend(self.protocol.assistant_header)
                    reply_start = len(current.token_ids)
                resumed = len(current.token_ids) > reply_start
                self.reply_text = None if resumed else ""

                # Read until new input, a stop, or the compaction threshold.
                stream = self.backend.generate_tokens(
                    current.token_ids, images=current.images, extra_body=extra_body
                )
                async with aclosing(stream):
                    while part := await self.env.request(anext(stream), interruptible=True):
                        chunk, text, reason, prompt_tokens = part
                        # vLLM reports the total size after expanding new images.
                        if prompt_tokens is not None:
                            current.image_token_overhead = prompt_tokens - len(current.token_ids)
                            if prompt_tokens >= self.backend.max_model_len:
                                outcome = "length"
                                return

                        # A scheduled event may fall inside this chunk.
                        accepted, events = self.env.advance(len(chunk))
                        if accepted < len(chunk):
                            chunk, text, reason = chunk[:accepted], "", None
                        if chunk:
                            current.token_ids.extend(chunk)
                            current.has_output = True
                        if self.reply_text is not None:
                            self.reply_text += text

                        if self.protocol.is_stop(chunk, reason):
                            reason = "stop"
                        elif current.context_size >= self.backend.max_model_len:
                            reason = "length"
                        elif chunk and reason is None and self.compactor.due(current.context_size):
                            reason = "compact"
                        if events or reason:
                            break
                        if self.reply_text is None and text:
                            # A pause can split a character across requests.
                            self.reply_text = await self.env.request(
                                self.backend.detokenize(current.token_ids[reply_start:]),
                                interruptible=True,
                            )
                            if self.env.close_reason:
                                return
                        yield chunk
                    else:
                        # Close the interrupted stream before waiting for input or resume.
                        continue

                # Recover the complete reply after a pause. Ignore an empty reply or EOS alone.
                if reason == "stop":
                    if len(current.token_ids) == reply_start or (
                        len(current.token_ids) == reply_start + 1
                        and self.protocol.is_stop(current.token_ids)
                    ):
                        self.reply_text = None
                    elif resumed and not events:
                        self.reply_text = await self.env.request(
                            self.backend.detokenize(current.token_ids[reply_start:])
                        )

                    # New input can supersede a reply until its tools are submitted.
                    events.extend(await self.env.receive())
                    dispatch = self.env.can_dispatch(events)
                    if not dispatch:
                        self.reply_text = None
                    elif self.env.schemas:
                        try:
                            calls = []
                            if self.reply_text:
                                calls = self.protocol.calls(
                                    self.reply_text,
                                    tools=self.env.schemas,
                                    token_ids=current.token_ids,
                                    start=reply_start,
                                )
                            if self.env.needs_correction and not calls:
                                _, answer = self.protocol.split_reply(self.reply_text or "")
                                if not answer:
                                    raise ValueError("The revised reply was empty")
                            self.env.submit(calls, self.session)
                            if calls:
                                self.tool_calls = calls
                                self.reply_text = None
                        except ValueError as error:
                            self.reply_text = None
                            events.append(self.env.invalid_action(error))
                    if dispatch:
                        reply_start = None
                elif reason != "compact":
                    self.reply_text = None

                # Expose the submitted batch with this chunk, including wait().
                if self.env.close_reason:
                    return
                yield chunk
                self.tool_calls = []

                if reason == "length":
                    outcome = "length"
                    return

                # Finish compaction before applying any new input.
                if reason == "compact":
                    new_trajectory = await self.env.request(
                        self.compactor.compact(self.session, extra_body=extra_body)
                    )
                    if new_trajectory is None:
                        outcome = "length"
                        return
                    self.session.trajectories.append(new_trajectory)
                    self.reply_text = None

                    # Keep the old reply boundary until queued interruptions are marked.
                    events.extend(await self.env.receive())
                    if not events:
                        reply_start = None
                elif not events:
                    events = await self.env.receive(idle=reason == "stop")
                    if not events:
                        outcome = reason
                        return
        except Exception:
            outcome = "error"
            raise
        finally:
            self.tool_calls = []
            if reply_start is not None:
                self.reply_text = None
            await self.env.close(reason=outcome)

    async def _add_events(self, events, *, extra_body):
        """Compact at most once before committing a batch of events."""
        current = self.session.current
        ids = await self.protocol.encode(self.backend, current.token_ids, events, self.env.schemas)
        if self.env.close_reason:
            return
        size = current.context_size + len(ids) + len(self.protocol.assistant_header)
        if current.has_output and self.compactor.due(size):
            current = await self.compactor.compact(self.session, extra_body=extra_body)
            if self.env.close_reason:
                return
            if current is None:
                await self.env.close(reason="length")
                return
            # The summary changes the boundary before the first event.
            ids = await self.protocol.encode(
                self.backend, current.token_ids, events, self.env.schemas
            )
            if self.env.close_reason:
                return
            self.session.trajectories.append(current)

        current.token_ids.extend(ids)
        for event in events:
            current.images.extend(event.images)
            if event.call_id and event.status != "running":
                self.session.unreported_calls.pop(event.call_id, None)
