# Desktop agent

**The agent brings windows forward and uses your mouse and keyboard without confirmation.** It sends screenshots of the selected window to your [vLLM vision server](../../README.md#quick-start) on request and every 512 generated tokens.

```bash
# From the repository root
pip install -e '.[example]'
python -m examples.desktop_agent \
  --model DeepSeek-V4.1-Flash-1214 --protocol deepseek-v4.1 \
  --base-url http://localhost:8000 --api-key EMPTY
```

Requires macOS 14+ and a trusted server. Grant Accessibility and Screen Recording access using **Permissions**. Use **Stop** to end a task.
