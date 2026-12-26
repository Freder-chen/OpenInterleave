# OpenInterleave

OpenInterleave lets a user message or tool result interrupt a vLLM reply. The model keeps the tokens it has already generated.

Tools run in the background. Each result reaches the model as soon as it is ready. If a tool call is invalid, the runtime skips the whole batch and tells the model what went wrong. The model can retry without a fixed limit. The runtime never repeats earlier actions.

Both demos need Python 3.10+ and a vLLM server with tokenization, detokenization and completions. Set `model`, `base_url` (ending in `/v1`) and `api_key` in [runtime_demo.py](examples/runtime_demo.py) or [desktop_demo/__main__.py](examples/desktop_demo/__main__.py).

The interface uses English. The model follows the language of your latest message unless you ask for another language.

## Qwen models

Both demos default to Qwen3.8. When you change `model`, select the matching protocol in the same file.

| Model | Protocol | Tool calls |
| --- | --- | --- |
| Qwen3 | `protocols.Qwen3Protocol` | JSON |
| Qwen3.5 | `protocols.Qwen3p5Protocol` | Nested tags |
| Qwen3.6 | `protocols.Qwen3p6Protocol` | Nested tags |
| Qwen3.8 | `protocols.Qwen3p8Protocol` | Nested tags |

Thinking is on by default. Pass `thinking=False` to the protocol to turn it off.

## Runtime Demo

To start a local server for the default model, run `vllm serve Qwen/Qwen3.8-27B --served-model-name Qwen3.8-27B`.

```bash
python -m pip install -e .
python examples/runtime_demo.py
```

The demo changes `17 + 25` to `17 + 26` after eight generated tokens. It prints reasoning and replies separately. Expect `Assistant > 43`.

## Desktop Demo

On macOS 14+, configure a vision model that supports multi-image chat completions in [`__main__.py`](examples/desktop_demo/__main__.py). Edit `SYSTEM` in [session.py](examples/desktop_demo/session.py) to change the desktop instructions.

```bash
python -m pip install -e '.[desktop]'
python examples/desktop_demo
```

Click **Permissions** and enable Screen Recording, Accessibility and Input Monitoring for the app you used to start the demo. Restart that app if macOS asks.

**The agent controls your real mouse and keyboard without asking for confirmation.** Actions can overlap, run commands, send messages, delete files or make payments. Each visual check sends screenshots of **all active displays** to the model over HTTP by default. The panel is excluded. Keep sensitive content off screen.

- Try "Open TextEdit and type Hello in a new document. Leave it unsaved." Expand the panel to see reasoning, tool calls and replies.
- Click the input field or **Pause** to pause. Send a new message or click **Resume** to check the screen and continue.
- Click **Stop** or press Esc twice within one second. This leaves completed actions in place.

## License

OpenInterleave uses the [Apache License 2.0](LICENSE). The Qwen protocols are adapted from [OpenRLHF-Agent](https://github.com/Freder-chen/OpenRLHF-Agent) under the same license. The [chat templates](src/openinterleave/protocol/templates) are copied unchanged.
