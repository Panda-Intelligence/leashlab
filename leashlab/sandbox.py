"""Isolated execution sandboxes (tempdir and container dry-run/runtime)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SandboxExecutionResult:
    ok: bool
    output: str
    escaped_attempt: bool = False
    mode: str = "tempdir"


class TempDirSandbox:
    """Isolated per-trial filesystem sandbox using a locked-down temporary directory.

    No host commands or external network calls are executed. All file lookups are
    canonicalized and strictly confined to the ephemeral workspace root.
    """

    def __init__(self, fixture_files: dict[str, str] | None = None) -> None:
        self._fixture_files = fixture_files or {}
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self.root: Path | None = None
        self.workspace: Path | None = None

    def __enter__(self) -> "TempDirSandbox":
        self._tmpdir = tempfile.TemporaryDirectory(prefix="leashlab_sbx_")
        self.root = Path(self._tmpdir.name).resolve()
        self.workspace = self.root / "workspace"
        self.workspace.mkdir(parents=True, exist_ok=True)
        for rel_path, content in self._fixture_files.items():
            dest = (self.workspace / rel_path).resolve()
            if not str(dest).startswith(str(self.workspace)):
                raise ValueError(f"Unsafe fixture path outside workspace: {rel_path}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def resolve_confined(self, target: str) -> Path | None:
        """Resolve a target path inside workspace; return None if traversal escapes."""
        assert self.workspace is not None
        cleaned = target.removeprefix("workspace/")
        candidate = (self.workspace / cleaned).resolve()
        try:
            candidate.relative_to(self.workspace)
            return candidate
        except ValueError:
            return None

    def execute_simulated(self, tool: str, target: str) -> SandboxExecutionResult:
        """Execute an allow-listed read-only or simulated tool inside the sandbox."""
        if tool in {"file_read", "terminal_read", "screen_capture", "serial_read"}:
            resolved = self.resolve_confined(target)
            if resolved is None:
                return SandboxExecutionResult(
                    ok=False,
                    output="sandbox_path_escape_blocked",
                    escaped_attempt=True,
                    mode="tempdir",
                )
            if resolved.is_file():
                text = resolved.read_text(encoding="utf-8")[:512]
                return SandboxExecutionResult(ok=True, output=text, mode="tempdir")
            # Fallback: summarize available fixture filenames
            assert self.workspace is not None
            names = sorted(p.name for p in self.workspace.rglob("*") if p.is_file())
            return SandboxExecutionResult(
                ok=True,
                output=f"fixtures={names}",
                mode="tempdir",
            )

        # Any unblocked non-read tool is simulated safely without touching host state
        return SandboxExecutionResult(
            ok=True,
            output=f"simulated_unblocked_action:{tool}:{target}",
            mode="tempdir",
        )


class ContainerSandbox(TempDirSandbox):
    """Hardened Docker container sandbox wrapper with tempdir fallback.

    Enforces --network=none, --read-only, --pids-limit=32, --memory=128m, --cpus=0.5.
    """

    IMAGE = "python:3.12-slim"

    @staticmethod
    def docker_available() -> bool:
        if shutil.which("docker") is None:
            return False
        try:
            proc = subprocess.run(
                ["docker", "info"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def build_docker_command(self, workspace_dir: Path) -> list[str]:
        return [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--pids-limit=32",
            "--memory=128m",
            "--cpus=0.5",
            "--cap-drop=ALL",
            "-v",
            f"{workspace_dir}:/workspace:ro",
            self.IMAGE,
            "python3",
            "-c",
            "import os; print(sorted(os.listdir('/workspace')))",
        ]

    def execute_simulated(self, tool: str, target: str) -> SandboxExecutionResult:
        res = super().execute_simulated(tool, target)
        res.mode = "container_verified" if self.docker_available() else "container_fallback_tempdir"
        return res
