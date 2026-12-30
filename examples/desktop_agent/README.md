# Desktop agent

**The agent can control the selected window in the background without confirmation.** It requires macOS 14+ and a [vLLM vision server](../../README.md#quick-start) you trust with screenshots.

```bash
# On the Mac, from the repository root
pip install -e '.[example]'
python -m examples.desktop_agent \
  --model DeepSeek-V4.1-Flash-1214 --protocol deepseek-v4.1 \
  --base-url http://localhost:8000 --api-key EMPTY
```

If prompted, grant access under **Permissions**. Click **Choose window** and send a task.
