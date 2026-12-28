# OpenInterleave

OpenInterleave is a Python runtime for agents that accept new input while generating a reply or running tools.

## Design

Runtime streams token IDs and text from vLLM. Tools run concurrently, and Environment delivers each result as it arrives. A user message or tool result interrupts the active stream. Runtime appends the event to the tokens generated so far and resumes generation.

![A user interrupts generation while a background read continues.](assets/architecture.svg)

## Installation

```bash
# Python 3.10+ · choose one
pip install -e .             # Runtime only
pip install -e '.[example]'  # Runtime and all examples
```

## Quick start

Serve `Qwen3.8-27B` with vLLM, then run the code below. The second message arrives after 8 generated tokens.

```python
import asyncio
from contextlib import aclosing

from openinterleave import Environment, Event, Runtime, Trajectory
from openinterleave.backend import OpenAICompletionsBackend
from openinterleave.protocol import Qwen3p8Protocol


async def main():
    backend = OpenAICompletionsBackend(
        model="Qwen3.8-27B", base_url="http://localhost:8000/v1"
    )
    runtime = Runtime(backend, Qwen3p8Protocol())
    env = Environment()
    trajectory = Trajectory()

    env.user("Plan a detailed seven-day trip to Japan.")
    env.user("Change of plan. Just name the capital of that country.", at=8)

    async with aclosing(backend):
        async for item in runtime.stream(env, trajectory):
            if isinstance(item, Event):
                if item.interrupted:
                    print(f"Interrupted after {env.model_tokens} tokens")
                print("User >", item.text)

        _, answer = runtime.protocol.split_reply(trajectory.reply_text or "")
        print("Assistant >", answer)


asyncio.run(main())
```

## Examples

| Example | Run from the repository root |
| --- | --- |
| [Flight search](examples/runtime_demo.py) | `python -m examples.runtime_demo` |
| [Coding agent](examples/coding_agent/README.md) | `python -m examples.coding_agent` |
| [Desktop agent](examples/desktop_agent/README.md) (macOS 14+) | `python -m examples.desktop_agent` |

[Apache 2.0](LICENSE) · Qwen protocols and templates adapted from [OpenRLHF-Agent](https://github.com/Freder-chen/OpenRLHF-Agent/tree/9cf4e7090706911b4860667edebd43327605fbd6/src/openrlhf_agent/model/protocols).
