"""Unified LLM client wrappers with disk caching and retries.

Supports four model families used in this study:
- gpt-5 via the official OpenAI SDK
- anthropic/claude-sonnet-4.5 via OpenRouter
- google/gemini-2.5-pro via OpenRouter
- meta-llama/llama-3.3-70b-instruct via OpenRouter
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Optional

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type


CACHE_DIR = Path(__file__).resolve().parent.parent / "results" / "api_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


MODELS = {
    "gpt-5":       {"provider": "openai",     "id": "gpt-5"},
    "claude-4.5":  {"provider": "openrouter", "id": "anthropic/claude-sonnet-4.5"},
    "gemini-2.5":  {"provider": "openrouter", "id": "google/gemini-2.5-pro"},
    "llama-3.3":   {"provider": "openrouter", "id": "meta-llama/llama-3.3-70b-instruct"},
}


_openai_client: Optional[OpenAI] = None
_openrouter_client: Optional[OpenAI] = None


def _openai() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI()
    return _openai_client


def _openrouter() -> OpenAI:
    global _openrouter_client
    if _openrouter_client is None:
        _openrouter_client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_KEY"],
        )
    return _openrouter_client


def _cache_key(model: str, messages: list[dict], temperature: float, max_tokens: int, seed: int) -> Path:
    payload = json.dumps(
        {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, "seed": seed},
        sort_keys=True, ensure_ascii=False,
    ).encode("utf-8")
    h = hashlib.sha256(payload).hexdigest()[:24]
    return CACHE_DIR / f"{h}.json"


@retry(
    wait=wait_exponential(multiplier=2, min=2, max=60),
    stop=stop_after_attempt(4),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _call_openai(model_id: str, messages: list[dict], temperature: float, max_tokens: int, seed: int) -> str:
    # GPT-5 family uses max_completion_tokens and does not accept temperature/top_p.
    kwargs = {"model": model_id, "messages": messages, "max_completion_tokens": max_tokens}
    if seed is not None:
        kwargs["seed"] = seed
    r = _openai().chat.completions.create(**kwargs)
    return r.choices[0].message.content or ""


@retry(
    wait=wait_exponential(multiplier=2, min=2, max=60),
    stop=stop_after_attempt(4),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _call_openrouter(model_id: str, messages: list[dict], temperature: float, max_tokens: int, seed: int) -> str:
    kwargs = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if seed is not None:
        kwargs["seed"] = seed
    r = _openrouter().chat.completions.create(**kwargs)
    return r.choices[0].message.content or ""


def chat(
    model: str,
    messages: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 1024,
    seed: int = 42,
    use_cache: bool = True,
) -> str:
    """Send a chat completion. Caches on disk by (model, messages, sampling params, seed)."""
    if model not in MODELS:
        raise KeyError(f"Unknown model {model!r}; choose from {list(MODELS)}")
    cfg = MODELS[model]
    cache_path = _cache_key(model, messages, temperature, max_tokens, seed)
    if use_cache and cache_path.exists():
        return json.loads(cache_path.read_text())["content"]

    if cfg["provider"] == "openai":
        content = _call_openai(cfg["id"], messages, temperature, max_tokens, seed)
    else:
        content = _call_openrouter(cfg["id"], messages, temperature, max_tokens, seed)

    cache_path.write_text(json.dumps({"content": content, "ts": time.time()}))
    return content
