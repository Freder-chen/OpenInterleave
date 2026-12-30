"""Stream user messages, tool results and model tokens."""

from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import replace

from .backend import VLLMBackend
from .context import Compactor, ContextError, Session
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
        self.finish_reason: str | None = None

    async def stream(
        self, *, extra_body: dict | None = None
    ) -> AsyncGenerator[Event | list[int], None]:
        """Yield input events and accepted tokens. Consume once per runtime."""
        reply_start = None
        try:
            events = await self.env.receive(idle=True)
            while events is not None and not self.env.close_reason:
                if self.env.paused or (not events and reply_start is not None):
                    events.extend(await self.env.receive() or ())
                # Commit the whole batch before exposing any of its events.
                if events:
                    if reply_start is not None:
                        index = next((i for i, e in enumerate(events) if e.role == "user"), 0)
                        events[index] = replace(events[index], interrupted=True)
                    if self.env.can_generate:
                        await self.env.before_reply(events)
                    reply_start = None
                    self.reply_text = None
                    await self._add_events(events, extra_body=extra_body)
                    for event in events:
                        if self.env.close_reason:
                            return
                        yield event
                    events = await self.env.receive() or []
                    if events or self.env.close_reason:
                        continue

                # Start a reply or resume the accepted prefix.
                current = self.session.current
                if reply_start is None:
                    if (
                        current.context_size + len(self.protocol.assistant_header)
                        >= self.backend.max_model_len
                    ):
                        if current.images:
                            raise ContextError("The prompt exceeds the model's context window")
                        self.finish_reason = "length"
                        return
                    current.token_ids.extend(self.protocol.assistant_header)
                    reply_start = len(current.token_ids)
                    self.reply_text = ""
                resumed = len(current.token_ids) > reply_start
                if resumed:
                    self.reply_text = None

                # Stream until new input, a stop, or the compaction threshold.
                stream = self.backend.generate_tokens(
                    current.token_ids, images=current.images, extra_body=extra_body
                )
                async with aclosing(stream):
                    while part := await self.env.request(anext(stream), optional=True):
                        chunk, text, reason, prompt_tokens = part
                        # vLLM reports the total size after expanding new images.
                        if prompt_tokens is not None and prompt_tokens != current.context_size:
                            current.image_token_overhead = prompt_tokens - len(current.token_ids)
                            if prompt_tokens >= self.backend.max_model_len:
                                raise ContextError("The prompt exceeds the model's context window")
                            self.compactor.check_prompt_size(prompt_tokens)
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
                        elif reason in (None, "length") and self.compactor.due(
                            current.context_size
                        ):
                            reason = "compact"
                        if events or reason:
                            break
                        if self.reply_text is None and text:
                            # A split character can make the first resumed delta echo the prompt.
                            self.reply_text = await self.env.request(
                                self.backend.detokenize(current.token_ids[reply_start:]),
                                optional=True,
                            )
                            if self.env.close_reason:
                                return
                        yield chunk
                    else:
                        # Close the interrupted stream before waiting for input or resume.
                        continue

                # Recheck input after decoding, before any tool can run.
                if reason == "stop":
                    if len(current.token_ids) == reply_start or (
                        len(current.token_ids) == reply_start + 1
                        and self.protocol.is_stop(current.token_ids)
                    ):
                        self.reply_text = None
                    elif resumed and self.env.can_dispatch(events):
                        # Parse the complete reply from its accepted tokens.
                        self.reply_text = await self.env.request(
                            self.backend.detokenize(current.token_ids[reply_start:])
                        )
                    events.extend(await self.env.receive() or ())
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
                                if not self.protocol.split_reply(self.reply_text or "")[1]:
                                    raise ValueError("The revised reply was empty")
                            self.env.submit(calls, self.session)
                            if calls:
                                self.reply_text = None
                        except ValueError as error:
                            self.reply_text = None
                            events.append(self.env.invalid_action(error))
                    if dispatch or not events:
                        reply_start = None
                elif reason != "compact":
                    self.reply_text = None
                if self.env.close_reason:
                    return
                yield chunk

                if reason == "compact":
                    new_trajectory = await self.env.request(
                        self.compactor.compact(
                            current,
                            self.session.unreported_calls,
                            extra_body=extra_body,
                            prepare_reply=not events,
                        )
                    )
                    if new_trajectory is None:
                        return
                    self.session.trajectories.append(new_trajectory)
                    self.reply_text = None

                    # Keep the old reply boundary until queued interruptions are marked.
                    events.extend(await self.env.receive() or ())
                    if not events:
                        reply_start = None
                elif events:
                    continue
                elif reason == "stop":
                    events = await self.env.receive(idle=True)
                else:
                    events = await self.env.receive()
                    if not events:
                        self.finish_reason = reason
                        return
            self.finish_reason = "stop"
        except Exception:
            self.finish_reason = "error"
            raise
        finally:
            if reply_start is not None:
                self.reply_text = None
            self.finish_reason = self.env.close_reason or self.finish_reason or "cancelled"
            await self.env.close()

    async def _add_events(self, events, *, extra_body):
        """Compact at most once before committing a batch of events."""
        current = self.session.current
        ids = await self.env.request(
            self.protocol.encode(self.backend, current.token_ids, events, self.env.schemas)
        )
        if ids is None:
            return

        size = current.context_size + len(ids) + len(self.protocol.assistant_header)
        if not current.has_output:
            self.compactor.check_prompt_size(size)
        elif self.compactor.due(size):
            current = await self.env.request(
                self.compactor.compact(
                    current,
                    self.session.unreported_calls,
                    extra_body=extra_body,
                    prepare_reply=not any(e.images for e in events),
                )
            )
            if current is None:
                return
            # The summary changes the boundary before the first event.
            ids = await self.env.request(
                self.protocol.encode(self.backend, current.token_ids, events, self.env.schemas)
            )
            if ids is None:
                return
            self.compactor.check_prompt_size(
                current.context_size + len(ids) + len(self.protocol.assistant_header)
            )
            self.session.trajectories.append(current)

        current.token_ids.extend(ids)
        for event in events:
            current.images.extend(event.images)
            if event.call_id and event.status != "running":
                self.session.unreported_calls.pop(event.call_id, None)
