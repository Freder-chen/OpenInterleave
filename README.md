# OpenInterleave

Interrupt a running model with a user message or tool result. Every input comes from the [environment](src/openinterleave/environment.py), including the first prompt.

```python
env = Environment()
env.user("Explain how to calculate 17 + 25 step by step.")
env.user("Use 17 + 26 instead. Reply with just the number.", at=5)

runtime = Runtime(backend, QwenProtocol(), chunk_size=8)
trajectory = Trajectory()
async for item in runtime.stream(env, trajectory):
    if isinstance(item, Event):
        print(item.role, item.text)
    else:
        print("tokens", item)
```

The environment limits the first request to five tokens. The [runtime](src/openinterleave/runtime.py) keeps those tokens and appends the update. `env.model_tokens` counts only sampled tokens. `trajectory.token_ids` includes the full prompt, all events and every reply.

## Run the demo

Start vLLM on the inference host.

```bash
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1
```

Run the [demo](examples/runtime_demo.py) with Python 3.10+ in another terminal.

```bash
python -m pip install -e .
python examples/runtime_demo.py
```

The client needs only the OpenAI Python SDK. Set `OPENINTERLEAVE_BASE_URL` (default `http://127.0.0.1:8000/v1`) and optionally `OPENINTERLEAVE_API_KEY` for a remote server. The [backend](src/openinterleave/backend.py) uses vLLM's `/tokenize`, `/v1/completions` with token IDs, and `/detokenize` on the same server.

## Sessions

- Create one runtime and protocol per served model. The protocol caches that model's control token IDs. Give each stream its own environment and trajectory.
- Schedule input with `env.user(text, at=n)` before decoding. For live input, use `Environment(interactive=True)`, call `env.user(text)` from another task and `await env.close()` on disconnect. Read `trajectory.finish_reason` when the stream ends.
- Register [tools](src/openinterleave/tools.py) with `Environment(tools)`. By default, decoding continues and results arrive as they finish. Set `wait_for_tools=True` to wait for a whole batch in call order.
- Live input interrupts a partial reply at the next chunk boundary. A user update or disconnect before dispatch cancels the pending call. A result from an earlier tool still allows a completed call to run.
- Choose [QwenProtocol](src/openinterleave/protocol/qwen.py) for Qwen3 or [DeepSeekProtocol](src/openinterleave/protocol/deepseek.py) for DeepSeek-V4-Flash. Both accept `system` and `thinking` (default `True`). vLLM renders the initial prompt. The protocol formats subsequent input and reads completed tool calls.

OpenRLHF-Agent inspired the separation of model, environment and runtime responsibilities.
