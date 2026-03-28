"""Aider CLI agent implementation."""

from __future__ import annotations

import signal
import subprocess
from typing import Any

from ..core import Agent, RunResult, AgentEvent
from ..streaming import StreamRenderer


class AiderAgent(Agent):
    """Agent wrapper for Aider CLI.

    Uses `aider --message "prompt" --yes-always --no-stream` for programmatic access.
    One instance = one session. Subsequent run() calls restore chat history.

    Note: Aider has no structured output format, so events are synthesized
    from stdout/stderr capture.

    Example:
        agent = AiderAgent(model="claude-3-5-sonnet-20241022")
        r1 = agent.run("Add error handling")
        r2 = agent.run("Also add logging")
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        cwd: str | None = None,
        stream: bool = True,
        extra_args: list[str] | None = None,
        auto_commits: bool = False,
    ):
        """Initialize Aider agent.

        Args:
            model: Model to use
            cwd: Working directory (default: current directory)
            stream: Stream output to terminal in real-time
            extra_args: Additional CLI arguments
            auto_commits: Enable auto-commits (default: False for automation safety)
        """
        super().__init__(cwd=cwd, stream=stream, extra_args=extra_args)
        self._model = model
        self._auto_commits = auto_commits
        self._renderer = StreamRenderer() if stream else None
        self._process: subprocess.Popen[str] | None = None
        self._interrupted = False

        # Set up signal handler
        self._original_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._handle_sigint)

    def _handle_sigint(self, signum: int, frame: Any) -> None:
        """Handle Ctrl+C by forwarding to subprocess."""
        self._interrupted = True
        if self._process is not None and self._process.poll() is None:
            try:
                self._process.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass

    def _build_command(self, prompt: str) -> list[str]:
        """Build the aider CLI command."""
        cmd = ["aider"]

        # Message
        cmd.extend(["--message", prompt])

        # Auto-approve
        cmd.append("--yes-always")

        # No streaming for cleaner capture
        cmd.append("--no-stream")

        # No pretty for cleaner output
        cmd.append("--no-pretty")

        # Session continuity
        if self._has_run:
            cmd.append("--restore-chat-history")

        # Auto-commits
        if not self._auto_commits:
            cmd.append("--no-auto-commits")

        # Model
        if self._model:
            cmd.extend(["--model", self._model])

        # Extra args
        cmd.extend(self._extra_args)

        return cmd

    def run(self, prompt: str) -> RunResult:
        """Run Aider with the given prompt.

        Args:
            prompt: The instruction/prompt for Aider

        Returns:
            RunResult with the response text and metadata
        """
        cmd = self._build_command(prompt)

        # Prepare result accumulator
        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        events: list[dict] = []

        # Synthesize start event
        events.append({"type": "start"})
        if self._renderer:
            self._renderer.safe_render_event("start", {}, {})

        # Spawn process
        self._process = subprocess.Popen(
            cmd,
            cwd=self._cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            bufsize=1,
        )

        # Stream and capture output
        try:
            assert self._process.stdout is not None
            assert self._process.stderr is not None

            # Read both streams
            import select

            streams = [self._process.stdout, self._process.stderr]
            while True:
                readable, _, _ = select.select(streams, [], [], 0.1)

                for stream in readable:
                    line = stream.readline()
                    if line:
                        if stream is self._process.stdout:
                            stdout_lines.append(line)
                            if self._renderer:
                                self._renderer.safe_render_event(
                                    "text", {"text": line}, {}
                                )
                        else:
                            stderr_lines.append(line)

                # Check if process finished
                if self._process.poll() is not None:
                    # Drain remaining output
                    for stream in streams:
                        for line in stream:
                            if stream is self._process.stdout:
                                stdout_lines.append(line)
                            else:
                                stderr_lines.append(line)
                    break

        finally:
            self._process.stdout.close() if self._process.stdout else None
            self._process.stderr.close() if self._process.stderr else None
            returncode = self._process.wait()
            self._process = None

        # Mark as run for session continuation
        self._has_run = True

        # Build result
        full_text = "".join(stdout_lines)
        ok = returncode == 0 and not self._interrupted

        # Synthesize stop event
        events.append({"type": "stop"})
        if self._renderer:
            self._renderer.safe_render_event("stop", {}, {})

        return RunResult(
            text=full_text,
            ok=ok,
            cost=None,  # Aider doesn't expose cost
            usage=None,  # Aider doesn't expose usage
            raw_events=events,
            meta={
                "returncode": returncode,
                "stderr": "".join(stderr_lines),
            },
        )

    def close(self) -> None:
        """Clean up resources."""
        signal.signal(signal.SIGINT, self._original_sigint)

        if self._process is not None and self._process.poll() is None:
            try:
                self._process.terminate()
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
            except ProcessLookupError:
                pass
            self._process = None
