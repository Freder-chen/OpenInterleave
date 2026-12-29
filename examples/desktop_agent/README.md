# Desktop agent

Requires macOS 14+ and a trusted [vLLM 0.32.0+ server](../../README.md#quick-start) with vision support.

**The agent can control your mouse and keyboard without confirmation and send screenshots of all displays to the server.**

```bash
# From the repository root
pip install -e '.[example]'
python -m examples.desktop_agent
```

The panel lists missing permissions. Set `OPENINTERLEAVE_WATCH_SCREEN=1` to monitor local screen changes during a task.
