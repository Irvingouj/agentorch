#!/usr/bin/env python3
"""Example: Rewriting the backend-test-dsl-loop script using agentorch.

This demonstrates how agentorch simplifies agent orchestration.
"""

from pathlib import Path
from agentorch import ClaudeCodeAgent

# --- Configuration (same as original) ---
ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "peipei-backend"
TEST_DIR = BACKEND / "play-admin" / "src" / "test" / "java" / "com" / "starry" / "admin" / "api"
INSTRUCTION = ROOT / "backend-test-dsl-night-loop.md"


def discover():
    """Discover Java test files."""
    return [
        p for p in sorted(TEST_DIR.glob("*.java"))
        if p.name.endswith("Test.java")
        and "abstract class " not in p.read_text()
        and "@Test" in p.read_text()
    ]


def prompt_for(file: Path, log: Path | None = None) -> str:
    """Build prompt for a test file."""
    rel = file.relative_to(ROOT)
    inst = INSTRUCTION.relative_to(ROOT)

    if log is None:
        return f"""You are working in this repository:
{ROOT}

Read and follow this instruction file exactly:
{inst}

Target file for this iteration:
{rel}

Hard constraints:
1. Edit only this single target file unless a tiny testfw helper change is absolutely required.
2. Do not touch any other API test file in this iteration.
3. Prefer the fluent test DSL and the existing ApiTestBase / persona helpers.
4. Run only the single target test class yourself before ending this iteration.

Output format:
- First line: STATUS: DONE or STATUS: BLOCKED
- Then 3-8 short bullet points about what was done.
"""
    else:
        return f"""Test failed for {rel}. Log: {log}

Read and follow the instruction file again:
{inst}

Continue fixing only this file.

Output format:
- First line: STATUS: DONE or STATUS: BLOCKED
- Then 3-8 short bullet points.
"""


def run_test(file: Path) -> tuple[bool, Path]:
    """Run a single test class and return result + log path."""
    import subprocess

    log_dir = ROOT / "_tmp" / "backend-test-dsl-loop"
    log_dir.mkdir(parents=True, exist_ok=True)

    class_name = file.stem
    log_path = log_dir / f"{class_name}.log"

    cmd = f"mvn -pl play-admin -Dtest={class_name} test > '{log_path}' 2>&1"
    result = subprocess.run(
        ["/bin/zsh", "-lc", cmd],
        cwd=BACKEND,
        text=True,
        capture_output=True,
    )

    return result.returncode == 0, log_path


def extract_status(text: str) -> str:
    """Extract STATUS from agent output."""
    import re
    match = re.search(r"STATUS:\s*(DONE|BLOCKED)", text)
    if match:
        return match.group(1)
    return ""


# --- Main loop (the magic happens here) ---
def main():
    state = {"done": set(), "skipped": set()}

    for file in discover():
        key = str(file.relative_to(ROOT))
        if key in state["done"] or key in state["skipped"]:
            continue

        print(f"\n{'=' * 60}")
        print(f"Processing: {key}")
        print(f"{'=' * 60}")

        # Create agent - one per file, but session persists across retries
        agent = ClaudeCodeAgent(
            provider="kimi",
            cwd=str(ROOT),
            stream=True,
        )

        passed = False
        blocked = False

        for attempt in range(3):
            print(f"\n--- Attempt {attempt + 1} ---")

            # Get prompt (initial or retry)
            if attempt == 0:
                r = agent.run(prompt_for(file))
            else:
                r = agent.run(prompt_for(file, log_path))

            # Check for block
            if extract_status(r.text) == "BLOCKED":
                blocked = True
                break

            # Run test
            passed, log_path = run_test(file)

            if passed:
                state["done"].add(key)
                print(f"\n✓ PASS: {key}")
                break
            else:
                print(f"\n✗ TEST FAILED: {key}")
                print(f"  Log: {log_path}")

        if blocked:
            state["skipped"].add(key)
            print(f"\n⚠ BLOCKED: {key}")
        elif not passed:
            state["skipped"].add(key)
            print(f"\n✗ SKIP after max retries: {key}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
