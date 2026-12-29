# OpenInterleave

OpenInterleave is a Python runtime for agents that accept new input while generating a reply or running tools.

## Design

Runtime streams token IDs and text from vLLM. User messages and tool results interrupt generation. The model protocol renders each new event locally. Runtime appends its tokens to the accepted history and resumes.

Tools run concurrently. Environment delivers results as they arrive and reports which calls are still running. Later replies reuse identical in-flight calls.

![A user interrupts generation while a background read continues.](assets/architecture.svg)

## Installation

```bash
# Python 3.10+ · choose one
pip install -e .             # Runtime only
pip install -e '.[example]'  # Runtime and all examples
```

## Quick start

Serve `DeepSeek-V4.1-Flash-1214` with [vLLM](https://github.com/vllm-project/vllm).

```python
import asyncio

from openinterleave import Environment, Event, Runtime, Trajectory
from openinterleave.backend import VLLMBackend
from openinterleave.protocol import create_protocol


async def main():
    env = Environment()
    trajectory = Trajectory()

    env.user("Plan a detailed seven-day trip to Japan.")
    env.user("Change of plan. Just name the capital of that country.", at=8)

    async with VLLMBackend(
        model="DeepSeek-V4.1-Flash-1214",
        base_url="http://localhost:8000/v1",
        api_key="EMPTY",
    ) as backend:
        runtime = Runtime(backend, create_protocol("deepseek-v4.1", effort="low"))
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
| [Coding agent](examples/coding_agent/README.md) | `python -m examples.coding_agent --help` |
| [Desktop agent](examples/desktop_agent/README.md) (macOS 14+) | `python -m examples.desktop_agent --help` |

[Apache 2.0](LICENSE) · Qwen protocols and templates adapted from [OpenRLHF-Agent](https://github.com/Freder-chen/OpenRLHF-Agent/tree/9cf4e7090706911b4860667edebd43327605fbd6/src/openrlhf_agent/model/protocols). DeepSeek V4.1 prompt formatting adapted from [vLLM](https://github.com/vllm-project/vllm/blob/main/vllm/tokenizers/deepseek_v41_encoding.py).
