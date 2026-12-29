# Coding agent

Use an interactive terminal, a Git worktree and a trusted [vLLM 0.32.0+ server](../../README.md#quick-start). The model receives file contents and command output.

**The agent edits files and runs shell commands without confirmation.** Commands run with your permissions and can access files outside the worktree.

```bash
# From the repository root
pip install -e '.[example]'
python -m examples.coding_agent  # Optionally append a worktree path
```

Press Enter to send an update at any time. Scroll with the mouse or PgUp/PgDn. Type `/exit` to quit.
