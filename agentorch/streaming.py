"""Streaming output handling and formatting."""

from __future__ import annotations

import json
from typing import Any


def _coerce_preview_text(value: object) -> str:
    """Convert various types to string for preview display."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            else:
                try:
                    parts.append(json.dumps(item, ensure_ascii=False))
                except TypeError:
                    parts.append(str(item))
        return "\n".join(parts)
    if isinstance(value, dict):
        try:
            return json.dumps(value, ensure_ascii=False, indent=2)
        except TypeError:
            return str(value)
    return str(value)


def _summarize_long_text(
    text: object,
    max_lines: int = 10,
    max_chars: int = 800,
    context: str = "",
) -> str:
    """Create a compact preview of long text.

    Args:
        text: The text to summarize
        max_lines: Maximum lines to show
        max_chars: Maximum characters to show
        context: Context label (e.g., "stdout", "file content")
    """
    text = _coerce_preview_text(text).strip()
    if not text:
        return ""
    lines = text.splitlines()
    preview_lines = lines[:max_lines]
    preview = "\n".join(preview_lines)
    truncated = len(lines) > max_lines or len(text) > max_chars
    if len(preview) > max_chars:
        preview = preview[:max_chars].rstrip() + "..."
        truncated = True
    if truncated:
        prefix = f"{context} " if context else ""
        preview += f"\n... ({prefix}{len(lines)} lines, {len(text)} chars total)"
    return preview


class StreamRenderer:
    """Render agent events into compact terminal output.

    This keeps terminal output readable while the raw stream is still
    captured in full to log files or RunResult.raw_events.
    """

    def __init__(
        self,
        prefix: str = "",
        color: str | None = None,
        show_prompt: bool = True,
        show_tool_input: bool = True,
    ):
        """Initialize the renderer.

        Args:
            prefix: Prefix for all output lines (e.g., "[plan] ")
            color: Color name (for future ansi color support)
            show_prompt: Whether to display the prompt at start
            show_tool_input: Whether to display full tool input (not truncated)
        """
        self._prefix = prefix
        self._color = color
        self._show_prompt = show_prompt
        self._show_tool_input = show_tool_input
        self._text_open = False
        self._thinking_announced = False
        self._tool_announced = False
        self._tool_input_shown = False
        self._stop_shown = False

    def _end_text_line(self) -> None:
        """End any open text line."""
        if self._text_open:
            print()
            self._text_open = False

    def show_prompt(self, prompt: str) -> None:
        """Display the prompt being sent to the agent."""
        if not self._show_prompt:
            return
        self._end_text_line()
        preview = _summarize_long_text(prompt, max_lines=8, max_chars=600, context="prompt")
        print(f"{self._prefix}[prompt]")
        print(preview)
        print()

    def render_event(self, kind: str, data: dict, raw: dict) -> None:
        """Render a normalized agent event.

        Args:
            kind: Event kind (start, text, thinking, tool, tool_result, stop, etc.)
            data: Normalized event data
            raw: Original raw event
        """
        if kind == "start":
            self._end_text_line()
            session_id = data.get("session_id", "unknown")
            model = data.get("model", "unknown")
            print(f"{self._prefix}[agent:start] model={model} session={session_id}")

        elif kind == "text":
            text = data.get("text", "")
            if text:
                print(text, end="")
                self._text_open = True

        elif kind == "thinking":
            if not self._thinking_announced:
                self._end_text_line()
                print(f"{self._prefix}[thinking] ...")
                self._thinking_announced = True

        elif kind == "tool":
            self._end_text_line()
            self._tool_announced = True
            self._tool_input_shown = False
            tool_name = data.get("name", "unknown")
            print(f"{self._prefix}[tool] {tool_name}")

            # Show complete input from content_block if available
            tool_input = data.get("input", {})
            if tool_input and self._show_tool_input:
                self._end_text_line()
                preview = _summarize_long_text(
                    tool_input,
                    max_lines=20,
                    max_chars=2000,
                    context="input",
                )
                print(f"{self._prefix}[tool-input]")
                print(preview)
                self._tool_input_shown = True

        elif kind == "tool_input":
            # Accumulated by agent, displayed on tool_input_complete
            pass

        elif kind == "tool_input_complete":
            # Show the complete accumulated tool input
            if not self._tool_input_shown:
                self._end_text_line()
                tool_input = data.get("input", "")
                if tool_input:
                    preview = _summarize_long_text(
                        tool_input,
                        max_lines=20,
                        max_chars=2000,
                        context="input",
                    )
                    print(f"{self._prefix}[tool-input]")
                    print(preview)
                    self._tool_input_shown = True

        elif kind == "tool_result":
            self._end_text_line()
            body = data.get("content", "")
            command = data.get("command", "")
            exit_code = data.get("exit_code")

            # Show command if available
            if command:
                cmd_preview = _summarize_long_text(command, max_lines=1, max_chars=80, context="cmd")
                print(f"{self._prefix}[tool-result] {cmd_preview}")
            else:
                print(f"{self._prefix}[tool-result]")

            if exit_code is not None:
                status = "✓" if exit_code == 0 else f"✗ exit={exit_code}"
                print(f"{self._prefix}         {status}")

            # Show output
            if body:
                preview = _summarize_long_text(body, max_lines=12, max_chars=1000, context="stdout")
                if preview:
                    print(preview)

        elif kind == "stop":
            self._end_text_line()
            # Only show the most complete stop message
            if self._stop_shown and not data.get("cost") and not data.get("turns"):
                return
            turns = data.get("turns")
            cost = data.get("cost")
            reason = data.get("stop_reason", "unknown")
            msg = f"{self._prefix}[result] stop={reason}"
            if turns is not None:
                msg += f" turns={turns}"
            if cost is not None:
                msg += f" cost=${cost:.4f}"
            print(msg)
            self._stop_shown = True

        elif kind == "error":
            self._end_text_line()
            error_msg = data.get("message", "unknown error")
            print(f"{self._prefix}[error] {error_msg}")

    def render_raw_line(self, line: str) -> None:
        """Render a raw NDJSON/JSONL line (fallback for unknown events).

        Args:
            line: Raw JSON line from the stream
        """
        stripped = line.strip()
        if not stripped:
            return
        try:
            payload = json.loads(stripped)
            self._end_text_line()
            evt_type = payload.get("type", "unknown")
            print(f"{self._prefix}[raw:{evt_type}]")
        except json.JSONDecodeError:
            self._end_text_line()
            print(f"{self._prefix}[raw] {stripped[:100]}")

    def safe_render_event(self, kind: str, data: dict, raw: dict) -> None:
        """Render an event, catching any errors to avoid killing the loop."""
        try:
            self.render_event(kind, data, raw)
        except Exception as exc:
            self._end_text_line()
            print(f"{self._prefix}[renderer-error] {type(exc).__name__}: {exc}")

    def reset(self) -> None:
        """Reset renderer state for a new run."""
        self._thinking_announced = False
        self._tool_announced = False
        self._tool_input_shown = False
        self._stop_shown = False
