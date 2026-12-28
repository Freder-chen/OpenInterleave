"""Change the constraints while the model's flight search is running."""

import asyncio
import json
from contextlib import AsyncExitStack

from openinterleave import Environment, Event, Runtime, Tool, Trajectory, Wait
from openinterleave.backend import OpenAICompletionsBackend
from openinterleave.protocol import Qwen3p8Protocol


class SearchFlights(Tool):
    name = "search_flights"
    description = "List today's sample flights from Beijing to Shanghai."
    read_only = True

    async def call(self, arguments, context=None):
        # This sample data stands in for a slow, read-only service.
        await asyncio.sleep(1)
        return json.dumps(
            [
                {"flight": "OI101", "departure": "09:00", "CNY": 650},
                {"flight": "OI203", "departure": "15:30", "CNY": 880},
                {"flight": "OI304", "departure": "16:00", "CNY": 1250},
            ]
        )


async def main():
    backend = OpenAICompletionsBackend(model="Qwen3.8-27B", base_url="http://localhost:8000/v1")
    runtime = Runtime(backend, Qwen3p8Protocol())
    env = Environment(tools=[SearchFlights(), Wait()])
    trajectory = Trajectory()
    env.user(
        "Use search_flights once to find today's flights from Beijing to Shanghai. "
        "If you need the search result to continue, call wait()."
    )
    update = "Only afternoon departures under CNY 1000. Give just the matching flight number."

    async with AsyncExitStack() as stack:
        stack.push_async_callback(backend.aclose)
        async for item in runtime.stream(env, trajectory):
            if isinstance(item, Event):
                label = f"{item.call_id} {item.name} ({item.status})" if item.call_id else "User"
                print(f"{label} > {item.text}" if item.text else label)
            elif update and env.tools_running:
                # Simulate input arriving during the lookup while generation continues.
                print("Searching...")
                timer = asyncio.get_running_loop().call_later(0.1, env.user, update)
                stack.callback(timer.cancel)
                update = None

        _, answer = runtime.protocol.split_reply(trajectory.reply_text or "")
        print("Assistant >", answer)


if __name__ == "__main__":
    asyncio.run(main())
