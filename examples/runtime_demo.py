"""Interrupt a reply and show reasoning separately from the answer."""

import asyncio
from contextlib import aclosing

import openinterleave.protocol as protocols
from openinterleave import Environment, Event, Runtime, Trajectory
from openinterleave.backend import OpenAICompletionsBackend


def print_reply(protocol, text, *, interrupted=False):
    reasoning, answer = protocol.split_reply(text)
    if reasoning:
        label = "Reasoning (interrupted)" if interrupted and answer is None else "Reasoning"
        print(label, ">", reasoning)
    if answer or not interrupted:
        print(
            "Assistant (interrupted)" if interrupted else "Assistant", ">", answer or "(no answer)"
        )


async def main():
    env = Environment()
    env.user("Explain how to calculate 17 + 25 step by step.")
    env.user("Use 17 + 26 instead. Reply with just the number.", at=8)

    backend = OpenAICompletionsBackend(
        model="Qwen3.8-27B",
        base_url="http://localhost:8000/v1",
        api_key="EMPTY",
    )
    protocol = protocols.Qwen3p8Protocol(
        system="Reply in the user's language unless they ask for another language."
    )
    runtime = Runtime(backend, protocol, chunk_size=8)
    trajectory = Trajectory()
    reply = []
    async with aclosing(backend):
        async for item in runtime.stream(env, trajectory):
            if isinstance(item, Event):
                if reply:
                    print_reply(
                        protocol, await backend.detokenize(reply), interrupted=item.interrupted
                    )
                    reply.clear()
                print("Update" if item.interrupted else "User", ">", item.text)
            else:
                reply.extend(item)

        print_reply(protocol, await backend.detokenize(reply))


if __name__ == "__main__":
    asyncio.run(main())
