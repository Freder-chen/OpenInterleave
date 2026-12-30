# OpenInterleave

OpenInterleave is a Python runtime for agents that accept new input while generating a reply or running tools.

## Design

User messages and tool results interrupt generation. Runtime keeps the accepted token IDs, appends each new event and resumes.

Tools run concurrently while the model continues generating. Register `Wait()` to let the model call `wait()` for the next result or user message.

![A user interrupts generation while a tool keeps running.](assets/architecture.svg)

## Installation

```bash
# Python 3.10+ · choose one
pip install -e .             # Runtime only
pip install -e '.[example]'  # Runtime and all examples
```

## Quick start

Start [vLLM 0.32.0+](https://docs.vllm.ai/en/v0.32.0/serving/online_serving/token_in_token_out/) with `--enable-scale-out` to expose `/inference/v1/generate`. Keep the server tokenizer enabled.

```bash
vllm serve deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --served-model-name DeepSeek-V4.1-Flash-1214 --tensor-parallel-size 8 \
  --tokenizer-mode deepseek_v41 --enable-scale-out
```

```python
import asyncio

from openinterleave import Environment, Event, Runtime
from openinterleave.backend import VLLMBackend
from openinterleave.protocol import create_protocol


async def main():
    env = Environment()
    env.user("Plan a detailed seven-day trip to Japan.")
    env.user("Change of plan. Just name the capital of that country.", at=8)

    async with VLLMBackend(
        model="DeepSeek-V4.1-Flash-1214",
        base_url="http://localhost:8000",
        api_key="EMPTY",
    ) as backend:
        protocol = create_protocol("deepseek-v4.1", effort="low")
        runtime = Runtime(backend, protocol, env)
        async for item in runtime.stream():
            if isinstance(item, Event):
                if item.interrupted:
                    print(f"Interrupted after {env.model_tokens} tokens")
                print("User >", item.text)

        _, answer = protocol.split_reply(runtime.reply_text or "")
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
