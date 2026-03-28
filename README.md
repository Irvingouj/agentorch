# Agentorch

A composable Python framework for orchestrating coding agents (Claude Code, Codex CLI, Aider) programmatically.

## Philosophy

The user defines the pipeline. The framework provides clean programmatic access to agent CLIs with:
- **Session management**: One instance = one conversation
- **Streaming**: Real-time terminal output with compact formatting
- **Results**: Structured RunResult with text, cost, usage, and raw events

## Installation

```bash
pip install -e .
```

## Quick Start

```python
from agentorch import ClaudeCodeAgent

# One instance = one session
agent = ClaudeCodeAgent(provider="kimi", stream=True)

# Auto-continues session
r1 = agent.run("Plan the refactor")
r2 = agent.run("Implement it")  # same conversation

# Or use the shortcut
plan = agent("Plan the API changes")
```

## Supported Agents

### ClaudeCodeAgent

```python
from agentorch import ClaudeCodeAgent

agent = ClaudeCodeAgent(
    provider="kimi",        # Preset: anthropic, kimi, minimax, glm, fireworks
    model=None,              # Override model (optional)
    cwd="./project",         # Working directory
    stream=True,            # Stream to terminal
    extra_args=["--max-turns", "10"],
)

result = agent.run("Implement user authentication")

print(result.text)   # Assistant response
print(result.ok)     # Success check
print(result.cost)   # USD cost
print(result.usage)  # Token counts
```

**Provider presets** (handles env vars automatically):
- `anthropic` - Default Claude
- `kimi` - Kimi k2.5
- `minimax` - MiniMax M2.7
- `glm` - GLM 5.1
- `fireworks` - Fireworks AI routing

### CodexAgent

```python
from agentorch import CodexAgent

agent = CodexAgent(
    model="o4-mini",
    cwd="./project",
    stream=True,
)

result = agent.run("Add error handling")
```

### AiderAgent

```python
from agentorch import AiderAgent

agent = AiderAgent(
    model="claude-3-5-sonnet-20241022",
    cwd="./project",
)

result = agent.run("Refactor the auth module")
```

## Retry Loop Example

The framework handles session continuation. You write the loop:

```python
for file in files:
    agent = ClaudeCodeAgent(provider="kimi", stream=True)

    for attempt in range(3):
        if attempt == 0:
            r = agent.run(f"Plan changes for {file}")
        else:
            r = agent.run(f"Fix errors: {test_log}")

        if "BLOCKED" in r.text:
            break

        passed, test_log = run_test(file)
        if passed:
            break
```

## RunResult

```python
@dataclass
class RunResult:
    text: str           # Assistant response
    ok: bool           # Success (returncode == 0)
    cost: float | None # USD cost (Claude only)
    usage: dict | None # Token usage details
    raw_events: list   # Full event stream
    meta: dict         # session_id, model, etc.
```

## Example: Full Pipeline

See `examples/backend_test_dsl_loop.py` for a complete example of porting a 724-line shell script to ~60 lines using agentorch.

## License

MIT
