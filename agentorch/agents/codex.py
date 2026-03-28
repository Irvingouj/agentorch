"""OpenAI Codex CLI agent implementation."""

from __future__ import annotations

import json
import os
import signal
import subprocess
from typing import Any

from ..core import Agent, RunResult, AgentEvent
from ..streaming import StreamRenderer


class CodexAgent(Agent):
    """Agent wrapper for OpenAI Codex CLI.

    Uses `codex exec --json --full-auto` for programmatic access.
    One instance = one session. Subsequent run() calls resume/fork
    the conversation as needed.

    Example:
        agent = CodexAgent(model="o4-mini", stream=True)
        r1 = agent.run("Plan the refactor")
        r2 = agent.run("Now implement it")
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        cwd: str | None = None,
        stream: bool = True,
        extra_args: list[str] | None = None,
        full_auto: bool = True,
    ):
        """Initialize Codex agent.

        Args:
            model: Model to use (e.g., "o4-mini", "o3")
            cwd: Working directory (default: current directory)
            stream: Stream output to terminal in real-time
            extra_args: Additional CLI arguments
            full_auto: Use --full-auto (safer) vs --dangerously-bypass-approvals-and-sandbox
        """
        super().__init__(cwd=cwd, stream=stream, extra_args=extra_args)
        self._model = model
        self._full_auto = full_auto
        self._renderer = StreamRenderer() if stream else None
        self._process: subprocess.Popen[str] | None = None
        self._interrupted = False
        self._thread_id: str | None = None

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
        """Build the codex CLI command."""
        # Determine subcommand based on session state
        if self._has_run and self._thread_id:
            # Resume existing session
            cmd = ["codex", "exec", "resume", "--last"]
        else:
            # New session
            cmd = ["codex", "exec"]

        # Core flags
        cmd.extend([
            "--json",
            "--ephemeral",  # Don't persist to disk - we handle sessions
        ])

        # Approval mode
        if self._full_auto:
            cmd.append("--full-auto")
        else:
            cmd.append("--dangerously-bypass-approvals-and-sandbox")

        # Working directory
        cwd = self._cwd or os.getcwd()
        cmd.extend(["-C", cwd])

        # Skip git repo check if not in a repo
        cmd.append("--skip-git-repo-check")

        # Model
        if self._model:
            cmd.extend(["-m", self._model])

        # Extra args
        cmd.extend(self._extra_args)

        # Prompt
        cmd.append(prompt)

        return cmd

    def _parse_event(self, line: str) -> AgentEvent | None:
        """Parse a JSONL line into a normalized AgentEvent."""
        stripped = line.strip()
        if not stripped:
            return None

        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return None

        event_type = payload.get("type")

        # thread.started - session start
        if event_type == "thread.started":
            self._thread_id = payload.get("thread_id")
            return AgentEvent(
                kind="start",
                data={"session_id": self._thread_id},
                raw=payload,
            )

        # turn.started
        if event_type == "turn.started":
            return None  # Just a marker, no display needed

        # item.completed - content or command results
        if event_type == "item.completed":
            item = payload.get("item", {})
            item_type = item.get("type")

            if item_type == "agent_message":
                text = item.get("text", "")
                return AgentEvent(
                    kind="result",
                    data={"text": text},
                    raw=payload,
                )

            elif item_type == "command_execution":
                return AgentEvent(
                    kind="tool_result",
                    data={
                        "command": item.get("command", ""),
                        "output": item.get("aggregated_output", ""),
                        "exit_code": item.get("exit_code"),
                    },
                    raw=payload,
                )

        # turn.completed - final summary
        if event_type == "turn.completed":
            usage = payload.get("usage", {})
            return AgentEvent(
                kind="stop",
                data={
                    "usage": usage,
                    "input_tokens": usage.get("input_tokens"),
                    "output_tokens": usage.get("output_tokens"),
                    "cached_input_tokens": usage.get("cached_input_tokens"),
                },
                raw=payload,
            )

        return None

    def run(self, prompt: str) -> RunResult:
        """Run Codex with the given prompt.

        Args:
            prompt: The instruction/prompt for Codex

        Returns:
            RunResult with the response text and metadata
        """
        cmd = self._build_command(prompt)

        # Prepare result accumulator
        events: list[dict] = []
        full_text_parts: list[str] = []
        usage: dict | None = None

        # Spawn process
        self._process = subprocess.Popen(
            cmd,
            cwd=self._cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            bufsize=1,
        )

        # Stream and parse output
        try:
            assert self._process.stdout is not None
            for line in self._process.stdout:
                events.append(line)

                # Parse and render
                event = self._parse_event(line)
                if event:
                    if self._renderer:
                        self._renderer.safe_render_event(
                            event.kind, event.data, event.raw
                        )

                    # Extract data
                    if event.kind == "result":
                        text = event.data.get("text", "")
                        if text:
                            full_text_parts.append(text)
                    elif event.kind == "stop":
                        usage = event.data.get("usage")

        finally:
            if self._process.stdout:
                self._process.stdout.close()
            returncode = self._process.wait()
            self._process = None

        # Mark as run for session continuation
        self._has_run = True

        # Build result
        full_text = "".join(full_text_parts)
        ok = returncode == 0 and not self._interrupted

        # Extract cost if available (Codex doesn't provide cost, only tokens)
        cost = None

        return RunResult(
            text=full_text,
            ok=ok,
            cost=cost,
            usage=usage,
            raw_events=events,
            meta={
                "session_id": self._thread_id,
                "returncode": returncode,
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
