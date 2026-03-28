"""Claude Code CLI agent implementation."""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ..core import Agent, RunResult, AgentEvent
from ..providers import get_provider_env
from ..streaming import StreamRenderer


class ClaudeCodeAgent(Agent):
    """Agent wrapper for Claude Code CLI.

    Uses `claude -p --output-format stream-json --verbose` for programmatic access.
    One instance = one session. Subsequent run() calls automatically continue
    the conversation.

    Example:
        agent = ClaudeCodeAgent(provider="kimi", stream=True)

        # First run starts new session
        r1 = agent.run("Plan the refactor")

        # Second run continues same session
        r2 = agent.run("Now implement it")
    """

    def __init__(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        cwd: str | None = None,
        stream: bool = True,
        extra_args: list[str] | None = None,
        permission_mode: str = "dontAsk",
    ):
        """Initialize Claude Code agent.

        Args:
            provider: Provider preset ("anthropic", "kimi", "minimax", "glm", "fireworks")
            model: Model override (optional)
            cwd: Working directory (default: current directory)
            stream: Stream output to terminal in real-time
            extra_args: Additional CLI arguments
            permission_mode: Permission mode ("dontAsk", "bypassPermissions", etc.)
        """
        super().__init__(cwd=cwd, stream=stream, extra_args=extra_args)
        self._provider = provider or "anthropic"
        self._model = model
        self._permission_mode = permission_mode
        self._renderer = StreamRenderer() if stream else None
        self._process: subprocess.Popen[str] | None = None
        self._interrupted = False

        # Set up signal handler for graceful interruption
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
        # Don't raise - let the process handle it and exit naturally

    def _build_command(self, prompt: str) -> list[str]:
        """Build the claude CLI command."""
        cmd: list[str] = ["claude"]

        # Continue if we've already run
        if self._has_run:
            cmd.append("-c")

        cmd.extend([
            "-p",
            "--output-format", "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--permission-mode", self._permission_mode,
        ])

        if self._permission_mode == "bypassPermissions":
            cmd.append("--dangerously-skip-permissions")

        # Add working directory
        cwd = self._cwd or os.getcwd()
        cmd.extend(["--add-dir", cwd])

        # Model override
        if self._model:
            cmd.extend(["--model", self._model])

        # Extra args
        cmd.extend(self._extra_args)

        # Prompt separator and prompt
        cmd.extend(["--", prompt])

        return cmd

    def _parse_event(self, line: str) -> AgentEvent | None:
        """Parse an NDJSON line into a normalized AgentEvent."""
        stripped = line.strip()
        if not stripped:
            return None

        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return None

        top_type = payload.get("type")

        # system/init - session start
        if top_type == "system" and payload.get("subtype") == "init":
            return AgentEvent(
                kind="start",
                data={
                    "session_id": payload.get("session_id"),
                    "model": payload.get("model"),
                    "cwd": payload.get("cwd"),
                },
                raw=payload,
            )

        # stream_event - streaming content
        if top_type == "stream_event":
            event = payload.get("event", {})
            event_type = event.get("type")

            if event_type == "content_block_start":
                block = event.get("content_block", {})
                block_type = block.get("type")

                if block_type == "tool_use":
                    return AgentEvent(
                        kind="tool",
                        data={
                            "name": block.get("name"),
                            "id": block.get("id"),
                            "input": block.get("input", {}),
                        },
                        raw=payload,
                    )
                elif block_type == "thinking":
                    return AgentEvent(
                        kind="thinking",
                        data={},
                        raw=payload,
                    )

            elif event_type == "content_block_delta":
                delta = event.get("delta", {})
                delta_type = delta.get("type")

                if delta_type == "text_delta":
                    return AgentEvent(
                        kind="text",
                        data={"text": delta.get("text", "")},
                        raw=payload,
                    )
                elif delta_type == "thinking_delta":
                    return AgentEvent(
                        kind="thinking",
                        data={},
                        raw=payload,
                    )
                elif delta_type == "input_json_delta":
                    # Accumulate tool input deltas
                    partial_json = delta.get("partial_json", "")
                    return AgentEvent(
                        kind="tool_input",
                        data={"partial_json": partial_json},
                        raw=payload,
                    )

            elif event_type == "message_delta":
                stop_reason = event.get("delta", {}).get("stop_reason")
                if stop_reason:
                    return AgentEvent(
                        kind="stop",
                        data={"stop_reason": stop_reason},
                        raw=payload,
                    )

        # assistant - full assistant message
        if top_type == "assistant":
            msg = payload.get("message", {})
            content = msg.get("content", [])
            text_parts = []
            for block in content:
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))

            return AgentEvent(
                kind="result",
                data={"text": "".join(text_parts)},
                raw=payload,
            )

        # user - tool results
        if top_type == "user":
            msg = payload.get("message", {})
            content = msg.get("content", [])
            for block in content:
                if block.get("type") == "tool_result":
                    # Try to extract command from tool_result content
                    content_data = block.get("content", "")
                    command = None
                    exit_code = None

                    # Look for command in the content (often first line or embedded)
                    if isinstance(content_data, str):
                        lines = content_data.splitlines()
                        # Check if first line looks like a command
                        if lines and not lines[0].startswith(" "):
                            command = lines[0][:100]  # First line might be command

                    return AgentEvent(
                        kind="tool_result",
                        data={
                            "tool_use_id": block.get("tool_use_id"),
                            "content": content_data,
                            "command": command,
                            "exit_code": exit_code,
                        },
                        raw=payload,
                    )

        # result - final summary
        if top_type == "result":
            return AgentEvent(
                kind="stop",
                data={
                    "stop_reason": payload.get("stop_reason"),
                    "turns": payload.get("num_turns"),
                    "cost": payload.get("total_cost_usd"),
                    "usage": payload.get("usage"),
                },
                raw=payload,
            )

        return None

    def run(self, prompt: str) -> RunResult:
        """Run Claude Code with the given prompt.

        Args:
            prompt: The instruction/prompt for Claude

        Returns:
            RunResult with the response text and metadata
        """
        import os

        # Show prompt if streaming
        if self._renderer:
            self._renderer.show_prompt(prompt)
            self._renderer.reset()

        cmd = self._build_command(prompt)

        # Build environment with provider overrides
        env = get_provider_env(self._provider)

        # Prepare result accumulator
        events: list[dict] = []
        full_text_parts: list[str] = []
        session_id: str | None = None
        model: str | None = None
        cost: float | None = None
        usage: dict | None = None
        stop_reason: str | None = None
        turns: int | None = None

        # Track current tool input accumulation
        current_tool_name: str | None = None
        current_tool_input_parts: list[str] = []

        # Spawn process
        self._process = subprocess.Popen(
            cmd,
            cwd=self._cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            bufsize=1,
            env=env,
        )

        # Stream and parse output
        last_heartbeat = time.monotonic()
        try:
            assert self._process.stdout is not None
            while True:
                ready, _, _ = select.select([self._process.stdout], [], [], 5.0)
                if not ready:
                    now = time.monotonic()
                    if now - last_heartbeat >= 5.0:
                        print("[agentorch] waiting for agent...", file=sys.stderr)
                        last_heartbeat = now
                    if self._process.poll() is not None:
                        break
                    continue

                line = self._process.stdout.readline()
                if line == "":
                    if self._process.poll() is not None:
                        break
                    break

                events.append(line)
                last_heartbeat = time.monotonic()

                # Parse and render
                event = self._parse_event(line)
                if event:
                    # Accumulate tool input
                    if event.kind == "tool":
                        current_tool_name = event.data.get("name")
                        current_tool_input_parts = []
                    elif event.kind == "tool_input":
                        partial = event.data.get("partial_json", "")
                        if partial:
                            current_tool_input_parts.append(partial)
                    elif event.kind == "tool_result" and current_tool_name:
                        # Complete the tool input before showing result
                        if current_tool_input_parts and self._renderer:
                            full_input = "".join(current_tool_input_parts)
                            try:
                                # Try to parse as JSON for pretty printing
                                parsed = json.loads(full_input)
                                full_input = json.dumps(parsed, indent=2)
                            except json.JSONDecodeError:
                                pass
                            self._renderer.safe_render_event(
                                "tool_input_complete",
                                {"input": full_input},
                                {}
                            )
                        current_tool_name = None
                        current_tool_input_parts = []

                    if self._renderer:
                        self._renderer.safe_render_event(
                            event.kind, event.data, event.raw
                        )

                    # Extract data
                    if event.kind == "start":
                        session_id = event.data.get("session_id")
                        model = event.data.get("model")
                        # Reset renderer state for new run
                        if self._renderer:
                            self._renderer.reset()
                    elif event.kind == "text":
                        full_text_parts.append(event.data.get("text", ""))
                    elif event.kind == "result":
                        # Only use result text if we didn't capture from streaming
                        # (streaming text is more accurate for real-time display)
                        if not full_text_parts:
                            text = event.data.get("text", "")
                            if text:
                                full_text_parts.append(text)
                    elif event.kind == "stop":
                        if event.data.get("cost") is not None:
                            cost = event.data.get("cost")
                        if event.data.get("usage"):
                            usage = event.data.get("usage")
                        if event.data.get("stop_reason"):
                            stop_reason = event.data.get("stop_reason")
                        if event.data.get("turns") is not None:
                            turns = event.data.get("turns")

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

        return RunResult(
            text=full_text,
            ok=ok,
            cost=cost,
            usage=usage,
            raw_events=events,
            meta={
                "session_id": session_id,
                "model": model,
                "stop_reason": stop_reason,
                "turns": turns,
                "returncode": returncode,
            },
        )

    def close(self) -> None:
        """Clean up resources."""
        # Restore original signal handler
        signal.signal(signal.SIGINT, self._original_sigint)

        # Kill any running process
        if self._process is not None and self._process.poll() is None:
            try:
                self._process.terminate()
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
            except ProcessLookupError:
                pass
            self._process = None
