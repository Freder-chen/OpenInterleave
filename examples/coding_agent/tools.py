"""Read and edit files and run shell commands in a Git worktree."""

import asyncio
import json
import os
import signal
import subprocess
from contextlib import suppress
from dataclasses import dataclass

from openinterleave import Tool, ToolError

from .workspace import MAX_OUTPUT, Workspace

STRING = {"type": "string"}


@dataclass
class ReadFile(Tool):
    workspace: Workspace
    name = "read_file"
    description = "Read up to 120 lines of a worktree file. Line numbers start at 1."
    parameters = Tool.params({"path": STRING}, start={"type": "integer"})
    read_only = True

    async def call(self, arguments, context=None):
        page = await asyncio.to_thread(self.workspace.read, **arguments)
        self.workspace.track(arguments["path"])
        return json.dumps(page, ensure_ascii=False)


@dataclass
class Search(Tool):
    workspace: Workspace
    name = "search"
    description = "Search for literal text or omit query to list files. Filter paths by substring."
    parameters = Tool.params({}, query=STRING, path=STRING)
    read_only = True

    async def call(self, arguments, context=None):
        return await asyncio.to_thread(self.workspace.search, **arguments)


@dataclass
class ApplyPatch(Tool):
    workspace: Workspace
    name = "apply_patch"
    description = (
        "Apply a unified diff to one or more text files. Use --- a/path, +++ b/path and "
        "@@ -start,count +start,count @@ with context. Use /dev/null for a new file."
    )
    parameters = Tool.params({"patch": STRING})

    async def call(self, arguments, context=None):
        patch = (arguments["patch"].removesuffix("\n") + "\n").encode()
        async with self.workspace.actions:
            paths = await self.workspace.apply(patch)
        return "Applied changes to " + ", ".join(paths)


@dataclass
class Shell(Tool):
    workspace: Workspace
    name = "shell"
    description = "Run a shell command in the worktree. Return its exit code and output."
    parameters = Tool.params({"command": STRING})

    async def call(self, arguments, context=None):
        command = arguments["command"]
        if not command.strip() or "\0" in command or len(command) > MAX_OUTPUT:
            raise ToolError("Supply a nonempty shell command of at most 12000 characters.")
        async with self.workspace.actions:
            process = await asyncio.create_subprocess_exec(
                "/bin/sh",
                "-c",
                command,
                cwd=self.workspace.root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            tail = b""
            assert process.stdout is not None
            try:
                while block := await process.stdout.read(65536):
                    tail = (tail + block)[-MAX_OUTPUT:]
                code = await process.wait()
            except asyncio.CancelledError:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.communicate()
                raise
        return f"Exit code {code}\n{tail.decode(errors='replace')}"
