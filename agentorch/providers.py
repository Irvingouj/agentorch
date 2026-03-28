"""Provider preset configurations for Claude Code API endpoints."""

from __future__ import annotations

from typing import TypedDict


class ProviderConfig(TypedDict, total=False):
    """Configuration for a Claude Code compatible provider."""

    ANTHROPIC_BASE_URL: str
    ANTHROPIC_API_KEY: str | None  # If None, uses env var
    ANTHROPIC_MODEL: str
    ANTHROPIC_DEFAULT_OPUS_MODEL: str
    ANTHROPIC_DEFAULT_SONNET_MODEL: str
    ANTHROPIC_DEFAULT_HAIKU_MODEL: str
    CLAUDE_CODE_SUBAGENT_MODEL: str
    ENABLE_TOOL_SEARCH: str
    API_TIMEOUT_MS: str


# Provider presets for Claude Code compatible endpoints
PROVIDERS: dict[str, ProviderConfig] = {
    "anthropic": {
        # Default - no overrides needed
    },
    "kimi": {
        "ANTHROPIC_BASE_URL": "https://api.kimi.com/coding/",
        "ANTHROPIC_API_KEY": None,  # Uses KIMI_CODING_PLAN_KEY from env
        "ANTHROPIC_MODEL": "kimi-k2.5",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "kimi-k2.5",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "kimi-k2.5",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "kimi-k2.5",
        "CLAUDE_CODE_SUBAGENT_MODEL": "kimi-k2.5",
        "ENABLE_TOOL_SEARCH": "false",
    },
    "minimax": {
        "ANTHROPIC_BASE_URL": "https://api.minimaxi.com/anthropic",
        "ANTHROPIC_API_KEY": None,  # Uses MINIMAX_CODING_PLAN_KEY from env
        "ANTHROPIC_MODEL": "MiniMax-M2.7-highspeed",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "MiniMax-M2.7-highspeed",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "MiniMax-M2.7-highspeed",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "MiniMax-M2.7-highspeed",
        "CLAUDE_CODE_SUBAGENT_MODEL": "MiniMax-M2.7-highspeed",
        "ENABLE_TOOL_SEARCH": "false",
    },
    "glm": {
        "ANTHROPIC_BASE_URL": "https://api.z.ai/api/anthropic",
        "ANTHROPIC_API_KEY": None,  # Uses GLM_CODING_PLAN_KEY from env (as ANTHROPIC_AUTH_TOKEN)
        "ANTHROPIC_MODEL": "glm-5.1",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "glm-5.1",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "glm-5-turbo",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "glm-4.7-flash",
        "CLAUDE_CODE_SUBAGENT_MODEL": "glm-5-turbo",
        "API_TIMEOUT_MS": "3000000",
        "ENABLE_TOOL_SEARCH": "false",
    },
    "fireworks": {
        "ANTHROPIC_BASE_URL": "https://api.fireworks.ai/inference",
        "ANTHROPIC_API_KEY": None,  # Uses FIREWORK_AI_FIRE_PASS_KEY from env
        "ANTHROPIC_MODEL": "accounts/fireworks/routers/kimi-k2p5-turbo",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "accounts/fireworks/routers/kimi-k2p5-turbo",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "accounts/fireworks/routers/kimi-k2p5-turbo",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "accounts/fireworks/routers/kimi-k2p5-turbo",
        "CLAUDE_CODE_SUBAGENT_MODEL": "accounts/fireworks/routers/kimi-k2p5-turbo",
        "ENABLE_TOOL_SEARCH": "false",
    },
}


def get_provider_env(provider: str, base_env: dict | None = None) -> dict:
    """Get environment variables for a provider.

    Args:
        provider: Provider name (anthropic, kimi, minimax, glm, fireworks)
        base_env: Base environment to extend (default: os.environ)

    Returns:
        Environment dict with provider overrides applied
    """
    import os

    env = dict(base_env if base_env is not None else os.environ)
    config = PROVIDERS.get(provider)

    if not config:
        return env

    for key, value in config.items():
        if value is None:
            # Look up the expected env var name
            if key == "ANTHROPIC_API_KEY":
                # Different providers use different key names
                if provider == "kimi":
                    value = env.get("KIMI_CODING_PLAN_KEY")
                elif provider == "minimax":
                    value = env.get("MINIMAX_CODING_PLAN_KEY")
                elif provider == "fireworks":
                    value = env.get("FIREWORK_AI_FIRE_PASS_KEY")
            elif key == "ANTHROPIC_AUTH_TOKEN" or (
                key == "ANTHROPIC_API_KEY" and provider == "glm"
            ):
                # GLM uses GLM_CODING_PLAN_KEY as ANTHROPIC_AUTH_TOKEN
                value = env.get("GLM_CODING_PLAN_KEY")

        if value is not None:
            env[key] = value

    return env
