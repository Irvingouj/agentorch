"""Core types and base classes for agentorch."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal, Any


@dataclass
class AgentEvent:
    """A normalized event from any agent.

    Events are normalized across different CLI tools (Claude Code, Codex, Aider)
    to provide a consistent interface.

    Attributes:
        kind: The type of event (start, text, thinking, tool, etc.)
        data: Normalized event data (common across agents)
        raw: Original agent-specific event data (for power users)
    """

    kind: Literal[
        "start",
        "text",
        "thinking",
        "tool",
        "tool_input",
        "tool_result",
        "error",
        "stop",
        "result",
    ]
    data: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    """Result of a single agent run.

    Attributes:
        text: The primary text response from the assistant
        ok: True if the run completed successfully (returncode == 0, no fatal errors)
        cost: USD cost of the run (if available from the agent)
        usage: Token usage details (input_tokens, output_tokens, cache info, etc.)
        raw_events: Complete list of events from the run
        meta: Additional metadata (session_id, model, duration, etc.)
    """

    text: str = ""
    ok: bool = False
    cost: float | None = None
    usage: dict[str, Any] | None = None
    raw_events: list[dict] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        """Allow `if result:` to check success."""
        return self.ok


class Agent(ABC):
    """Base class for all coding agents.

    One instance = one session. All run() calls on the same instance
    automatically continue the conversation.

    Example:
        agent = ClaudeCodeAgent(provider="kimi")

        # First run starts new session
        r1 = agent.run("Plan the refactor")

        # Second run continues same session
        r2 = agent.run("Implement it")

        # New instance = new session
        agent2 = ClaudeCodeAgent(provider="kimi")
    """

    def __init__(
        self,
        *,
        cwd: str | None = None,
        stream: bool = True,
        extra_args: list[str] | None = None,
    ):
        """Initialize the agent.

        Args:
            cwd: Working directory for the agent (default: current directory)
            stream: Whether to stream output to terminal in real-time
            extra_args: Additional CLI arguments to pass to the underlying tool
        """
        self._cwd = cwd
        self._stream = stream
        self._extra_args = extra_args or []
        self._session_id: str | None = None
        self._has_run = False

    @abstractmethod
    def run(self, prompt: str) -> RunResult:
        """Run the agent with the given prompt.

        For a given instance, subsequent calls to run() automatically
        continue the conversation from previous calls.

        Args:
            prompt: The prompt/instruction for the agent

        Returns:
            RunResult containing the response and metadata
        """
        pass

    def __call__(self, prompt: str) -> str:
        """Convenience shortcut to get just the text response."""
        return self.run(prompt).text

    def close(self) -> None:
        """Clean up resources. Override in subclasses if needed."""
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
