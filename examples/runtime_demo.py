"""Interrupt a reply after five sampled tokens and print the updated answer."""

import asyncio
import os
from contextlib import aclosing

from openinterleave import (
    Environment,
    Event,
    OpenAICompletionsBackend,
    QwenProtocol,
    Runtime,
    Trajectory,
)


async def main():
    env = Environment()
    env.user("Explain how to calculate 17 + 25 step by step.")
    env.user("Use 17 + 26 instead. Reply with just the number.", at=5)

    backend = OpenAICompletionsBackend(
        model="Qwen/Qwen3-0.6B",
        base_url=os.getenv("OPENINTERLEAVE_BASE_URL", "http://127.0.0.1:8000/v1"),
        api_key=os.getenv("OPENINTERLEAVE_API_KEY"),
    )
    runtime = Runtime(backend, QwenProtocol(), chunk_size=8)
    trajectory = Trajectory()
    reply = []
    async with aclosing(backend):
        async for item in runtime.stream(env, trajectory):
            if isinstance(item, Event):
                print("Update" if item.interrupted else "User", ">", item.text)
                reply.clear()  # The trajectory still contains the interrupted reply.
            else:
                reply.extend(item)

        text = await backend.detokenize(reply)
        print("Assistant >", runtime.protocol.visible_text(text) or "(no answer)")


if __name__ == "__main__":
    asyncio.run(main())
