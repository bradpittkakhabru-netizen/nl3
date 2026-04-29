"""
Runtime settings loaded from environment variables.

Set these in your .env file or deployment environment:

  ANTHROPIC_API_KEY   — required to enable the LLM fallback
  LLM_ENABLED         — "true" (default) or "false" to force-disable LLM
  LLM_MODEL           — Claude model ID (default: claude-sonnet-4-6)
  LLM_MAX_TOKENS      — max tokens for LLM response (default: 4096)
  CACHE_FILE          — path to the pair cache JSON (default: pair_cache.json)
"""

import os
from pathlib import Path

ANTHROPIC_API_KEY: str = os.environ.get("ANTHROPIC_API_KEY", "")

_llm_env = os.environ.get("LLM_ENABLED", "true").strip().lower()
LLM_ENABLED: bool = (_llm_env == "true") and bool(ANTHROPIC_API_KEY)

LLM_MODEL: str = os.environ.get("LLM_MODEL", "claude-sonnet-4-6")

LLM_MAX_TOKENS: int = int(os.environ.get("LLM_MAX_TOKENS", "4096"))

CACHE_FILE: Path = Path(os.environ.get("CACHE_FILE", str(Path(__file__).parent / "pair_cache.json")))
