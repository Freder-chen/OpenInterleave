"""Files and change notifications for one Git worktree."""

import asyncio
import os
import subprocess
from itertools import islice
from pathlib import Path

from openinterleave import ToolError

MAX_FILE = 512 * 1024
MAX_OUTPUT = 12_000
PATCH_LINES = (b" ", b"+", b"-", b"@@ ", b"\\ ", b"diff --git ", b"index ")
FILE_MODES = (b"new file mode 100", b"deleted file mode 100")
EXCLUDED = {".git", ".venv", ".local", "node_modules", "__pycache__", "traces", ".ssh"}


def allowed(path: str) -> bool:
    file = Path(path)
    return (
        bool(file.name)
        and not file.is_absolute()
        and file.as_posix() == path
        and ".." not in file.parts
        and not any(
            part.lower() in EXCLUDED or part.lower().startswith(".env") for part in file.parts
        )
        and file.suffix.lower() not in {".pem", ".key", ".p12", ".pfx"}
        and path.isprintable()
    )


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        info = self.git("rev-parse", "--is-inside-work-tree", "--show-prefix")
        inside, _, prefix = info.partition(b"\n")
        if inside != b"true":
            raise ToolError("Expected a Git worktree.")
        self.prefix = os.fsdecode(prefix).removesuffix("\n")
        self.actions = asyncio.Lock()
        self._watched = {}
        self._outdated = set()

    def git(self, *args, data=b"") -> bytes:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", *args],
            cwd=self.root,
            input=data,
            capture_output=True,
        )
        if result.returncode and not (args[0] == "check-ignore" and result.returncode == 1):
            raise ToolError(result.stderr.decode(errors="replace").strip()[:1000] or "Git failed.")
        return result.stdout

    def files(self, path="."):
        listing = self.git(
            "--literal-pathspecs", "ls-files", "-coz", "--exclude-standard", "--", path
        )
        return sorted({name for name in os.fsdecode(listing).split("\0") if allowed(name)})

    def _file(self, path):
        file = self.root / path
        if not allowed(path) or file.resolve() != file or file.is_symlink():
            raise ToolError("Use a regular file inside the worktree, without symlinks.")
        return file

    def _read(self, path):
        file = self._file(path)
        if not file.is_file() or file.stat().st_size > MAX_FILE:
            raise ToolError("Expected a file of at most 512 KiB.")
        data = file.read_bytes()
        if b"\0" in data:
            raise ToolError("Binary files are unsupported.")
        return data.decode("utf-8")

    def read(self, path, start=1):
        if not allowed(path) or path not in self.files(path):
            raise ToolError("Choose a path from search.")
        if start < 1:
            raise ToolError("Line numbers start at 1.")
        text = self._read(path)
        lines = text.splitlines(keepends=True)
        page = "".join(lines[start - 1 : start + 119])
        return {"path": path, "start": start, "lines": len(lines), "text": page[:MAX_OUTPUT]}

    def search(self, query="", path=""):
        def matches():
            for name in self.files():
                if path not in name:
                    continue
                if not query:
                    yield name
                    continue
                try:
                    text = self._read(name)
                except (OSError, ValueError):
                    continue
                for number, line in enumerate(text.splitlines(), 1):
                    if query in line:
                        yield f"{name}:{number}: {line[:240]}"

        return "\n".join(islice(matches(), 40 if query else 100))[:MAX_OUTPUT] or "No matches."

    def _patch_files(self, patch: bytes):
        """Ask Git which files would change. Only ordinary text patches are supported."""
        if not patch or len(patch) > MAX_OUTPUT or b"\0" in patch:
            raise ToolError("Supply a nonempty text patch of at most 12000 bytes.")
        if any(
            line and not line.startswith(PATCH_LINES + FILE_MODES) for line in patch.split(b"\n")
        ):
            raise ToolError("Use unified text diffs without renames, mode changes or binaries.")
        stats = self.git("apply", "--numstat", "-z", data=patch)
        # Git reports repository-relative paths even when the CLI runs in a subdirectory.
        paths = [
            entry.split("\t", 2)[2].removeprefix(self.prefix)
            for entry in os.fsdecode(stats).split("\0")
            if entry
        ]
        if not paths:
            raise ToolError("No files to patch.")
        files = {path: self._file(path) for path in paths}
        names = b"".join(os.fsencode(f"./{path}\0") for path in files)
        if self.git("check-ignore", "-z", "--stdin", data=names):
            raise ToolError("Cannot patch an ignored file.")
        for path, file in files.items():
            if file.exists():
                self._read(path)
        return list(files)

    async def apply(self, patch: bytes):
        paths = await asyncio.to_thread(self._patch_files, patch)
        # Keep the final write on the event loop. A cancelled worker could otherwise edit later.
        self.git("apply", "--whitespace=nowarn", data=patch)
        for path in paths:
            self.track(path)
        return paths

    def _stamp(self, path):
        try:
            stat = self._file(path).stat()
            return stat.st_ino, stat.st_mtime_ns, stat.st_size
        except (OSError, ValueError):
            return None

    def track(self, path):
        self._watched[path] = self._stamp(path)
        self._outdated.discard(path)

    async def changes(self):
        """Coalesce external edits to files the agent has inspected."""
        revision = 0
        while True:
            await asyncio.sleep(1)
            changed = []
            for path, previous in self._watched.items():
                stamp = self._stamp(path)
                if previous != stamp:
                    changed.append(path)
                    self._watched[path] = stamp
            if changed:
                revision += 1
                self._outdated.update(changed)
                files = ", ".join(sorted(self._outdated))
                yield f"Workspace revision {revision}. Files changed on disk: {files}."
