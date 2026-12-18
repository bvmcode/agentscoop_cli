"""Small, single-line previews of LangChain payloads."""

from __future__ import annotations

import re
from collections.abc import Mapping
from itertools import islice
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_SECRET = re.compile(r"password|secret|api[_-]?key|token|authorization|cookie", re.I)


def clean(text: str, limit: int) -> str:
    """Keep untrusted values out of terminal escape sequences and bound the work."""
    sample = text[: limit * 4]
    single = " ".join(_CONTROL.sub(" ", _ANSI.sub("", sample)).split())
    if len(single) > limit or len(sample) < len(text):
        return single[: limit - 1].rstrip() + "…"
    return single


def token_text(token: str | list) -> str:
    if isinstance(token, str):
        return token
    return "".join(
        block if isinstance(block, str) else block.get("text", "")
        for block in token
        if isinstance(block, str) or (isinstance(block, dict) and block.get("type") == "text")
    )


def preview(value: Any, limit: int, depth: int = 0) -> str:
    """Show useful content without dumping message metadata or arbitrary object reprs."""
    if value is None:
        return ""
    if depth > 3:
        return "…"
    if isinstance(value, BaseMessage):
        calls = getattr(value, "tool_calls", None)
        if calls:
            return clean("Calling " + ", ".join(call["name"] for call in calls), limit)
        value = value.text
    if isinstance(value, Mapping):
        if "messages" in value and isinstance(value["messages"], (list, tuple)):
            messages = value["messages"]
            return preview(messages[-1] if messages else None, limit, depth + 1)
        if "role" in value and "content" in value:
            return preview(value["content"], limit, depth + 1)
        parts = []
        for key, item in islice(value.items(), 6):
            key = str(key)
            text = "•••" if _SECRET.search(key) else preview(item, limit, depth + 1)
            parts.append(f"{key}={text}")
        if len(value) > len(parts):
            parts.append("…")
        return clean("  ·  ".join(parts), limit)
    if isinstance(value, (list, tuple)):
        items = [preview(item, limit, depth + 1) for item in value[:4]]
        if len(value) > 4:
            items.append("…")
        return clean(", ".join(items), limit)
    if not isinstance(value, (str, int, float, bool)):
        return f"<{type(value).__name__}>"
    return clean(str(value), limit)


def model_result(response: LLMResult) -> tuple[Any, int | None]:
    """Prefer message usage, falling back to provider totals for legacy LLMs."""
    output = response.llm_output or {}
    usage = output.get("token_usage") or output.get("usage") or {}
    tokens = usage.get("total_tokens")
    if not response.generations or not response.generations[0]:
        return None, tokens
    first = response.generations[0][0]
    message = getattr(first, "message", None)
    if message is None:
        return first.text, tokens
    usage = getattr(message, "usage_metadata", None) or {}
    return message, usage.get("total_tokens", tokens)
