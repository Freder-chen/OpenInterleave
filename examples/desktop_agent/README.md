# Desktop agent

This macOS 14+ example passes window screenshots to `Runtime` as observations. Install [CuaDriver.app](https://cua.ai/docs/cua-driver/quickstart) for the agent cursor.

```bash
# From the repository root
pip install -e '.[example]'
cua-driver permissions grant  # Once per Mac
python -m examples.desktop_agent \
  --model DeepSeek-V4.1-Flash-1214 --protocol deepseek-v4.1 \
  --base-url http://localhost:8000 --api-key EMPTY
```

Use a [vLLM vision server](../../README.md#quick-start) you trust with window titles and screenshots. Desktop actions run without confirmation.
