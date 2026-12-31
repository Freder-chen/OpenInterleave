"""Change the constraints while the model's flight search is running."""

import asyncio
import json

from openinterleave import Environment, Event, Runtime, Tool, Wait
from openinterleave.backend import VLLMBackend
from openinterleave.protocol import create_protocol


class SearchFlights(Tool):
    name = "search_flights"
    description = "List today's sample flights from Beijing to Shanghai."

    async def call(self, arguments):
        # Simulate a slow search.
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
    env.emit(Event(
        "user", "Use search_flights once to find today's flights from Beijing to Shanghai. If you need the search result to continue, call wait()."
    ))
    update = Event(
        "user", "Only afternoon departures under CNY 1000. Give just the matching flight number."
    )

    async with VLLMBackend(
        model="DeepSeek-V4.1-Flash-1214", base_url="http://localhost:8000"
    ) as backend:
        runtime = Runtime(backend, create_protocol("deepseek-v4.1"), env)
        timer = None
        try:
            async for item in runtime.stream():
                if isinstance(item, Event):
                    label = (
                        f"{item.call_id} {item.name} ({item.status})" if item.call_id else "User"
                    )
                    print(f"{label} > {item.text}" if item.text else label)
                elif timer is None and env.tools_running:
                    print("Searching...")
                    timer = asyncio.get_running_loop().call_later(0.1, env.emit, update)
        finally:
            if timer:
                timer.cancel()

        _, answer = runtime.protocol.split_reply(runtime.reply_text or "")
        print("Assistant >", answer)


if __name__ == "__main__":
    asyncio.run(main())
