"""Agentorch - A composable Python framework for orchestrating coding agents."""

from .core import Agent, RunResult, AgentEvent
from .agents.claude import ClaudeCodeAgent
from .agents.codex import CodexAgent
from .agents.aider import AiderAgent

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "RunResult",
    "AgentEvent",
    "ClaudeCodeAgent",
    "CodexAgent",
    "AiderAgent",
]
