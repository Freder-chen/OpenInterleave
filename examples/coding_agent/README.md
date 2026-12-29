# Coding agent

Use an interactive terminal, a Git worktree and a trusted [vLLM 0.32.0+ server](../../README.md#quick-start). The model receives file contents and command output.

**The agent edits files and runs shell commands without confirmation.** Commands run with your permissions and can access files outside the worktree.

```bash
# From the repository root
pip install -e '.[example]'
python -m examples.coding_agent \
  --model DeepSeek-V4.1-Flash-1214 --protocol deepseek-v4.1 \
  --base-url http://localhost:8000/v1 --api-key EMPTY
```

Press Enter to send an update at any time. Scroll with the mouse or PgUp/PgDn. Type `/exit` to quit.
