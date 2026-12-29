"""Change the constraints while the model's flight search is running."""

import asyncio
import json

from openinterleave import Environment, Event, Runtime, Tool, Trajectory, Wait
from openinterleave.backend import VLLMBackend
from openinterleave.protocol import Qwen3p8Protocol


class SearchFlights(Tool):
    name = "search_flights"
    description = "List today's sample flights from Beijing to Shanghai."
    read_only = True

    async def call(self, arguments):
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
    env = Environment(tools=[SearchFlights(), Wait()])
    trajectory = Trajectory()
    env.user(
        "Use search_flights once to find today's flights from Beijing to Shanghai. "
        "If you need the search result to continue, call wait()."
    )
    update = "Only afternoon departures under CNY 1000. Give just the matching flight number."

    async with VLLMBackend(model="Qwen3.8-27B", base_url="http://localhost:8000/v1") as backend:
        runtime = Runtime(backend, Qwen3p8Protocol())
        timer = None
        try:
            async for item in runtime.stream(env, trajectory):
                if isinstance(item, Event):
                    label = (
                        f"{item.call_id} {item.name} ({item.status})" if item.call_id else "User"
                    )
                    print(f"{label} > {item.text}" if item.text else label)
                elif timer is None and env.tools_running:
                    print("Searching...")
                    timer = asyncio.get_running_loop().call_later(0.1, env.user, update)
        finally:
            if timer:
                timer.cancel()

        _, answer = runtime.protocol.split_reply(trajectory.reply_text or "")
        print("Assistant >", answer)


if __name__ == "__main__":
    asyncio.run(main())
