"""LangChain callbacks shared by the launcher and the explicit Python API."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import RLock
from time import perf_counter
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult
from langchain_core.tracers.context import register_configure_hook
from rich.console import Console

from .preview import clean, model_result, preview, token_text
from .terminal import Step, Timeline


def _count(n: int, label: str) -> str:
    return f"{n:,} {label}" + ("" if n == 1 else "s")


@dataclass
class _Trace:
    counts: Counter = field(default_factory=Counter)
    last_result: str = ""
    last_error: int | None = None

    def summary(self) -> list[str]:
        labels = {
            "model": "model call",
            "tool": "tool",
            "search": "retrieval",
            "tokens": "token",
            "error": "error",
        }
        return [_count(self.counts[k], label) for k, label in labels.items() if self.counts[k]]


@dataclass
class _Run:
    step: Step
    trace: _Trace
    prompt: str
    parent_id: UUID | None


def _name(kind: str, serialized: dict | None, kwargs: dict) -> str:
    serialized = serialized or {}
    model = (kwargs.get("metadata") or {}).get("ls_model_name") if kind == "model" else None
    path = serialized.get("id")
    fallback = path[-1] if isinstance(path, list) and path else kind
    name = kwargs.get("name") or model or serialized.get("name") or fallback
    return clean(str(name), 64) or kind


def _agent_wrapper(kwargs: dict) -> bool:
    """create_agent wraps model/tool callbacks in redundant graph nodes."""
    metadata = kwargs.get("metadata") or {}
    return (
        metadata.get("ls_integration") == "langchain_create_agent"
        and kwargs.get("name") in ("model", "tools")
        and metadata.get("langgraph_node") == kwargs["name"]
    )


class TraceHandler(BaseCallbackHandler):
    """Trace sync and async LangChain runs to stderr, keeping only active runs."""

    run_inline = True

    def __init__(
        self,
        *,
        console: Console | None = None,
        live: bool = True,
        metadata_only: bool = False,
        max_chars: int = 180,
    ):
        if max_chars < 1:
            raise ValueError("max_chars must be positive")
        self.metadata_only = metadata_only
        self.max_chars = max_chars
        self._timeline = Timeline(console or Console(stderr=True), live)
        self._runs: dict[UUID, _Run] = {}
        self._wrappers: dict[UUID, UUID] = {}
        self._lock = RLock()
        self._last: UUID | None = None
        self.started = False

    def close(self) -> None:
        """Release the live display even if a stream was abandoned partway through."""
        with self._lock:
            self._timeline.focus(None)
            self._runs.clear()
            self._wrappers.clear()

    def _begin(
        self, kind: str, serialized: dict | None, value: Any, kwargs: dict, detail: str = ""
    ) -> None:
        with self._lock:
            run_id = kwargs["run_id"]
            parent_id = kwargs.get("parent_run_id")
            parent_id = self._wrappers.get(parent_id, parent_id)
            parent = self._runs.get(parent_id)
            if parent and kind == "chain" and _agent_wrapper(kwargs):
                self._wrappers[run_id] = parent_id
                return
            trace = parent.trace if parent else _Trace()
            depth = parent.step.depth + 1 if parent else 0
            name = _name(kind, serialized, kwargs)
            trace.counts[kind] += 1
            if any(r.step.name == name for r in self._runs.values()):
                name += f" #{trace.counts[kind]}"
            step = Step(kind, name, depth, perf_counter())
            prompt = "" if self.metadata_only else preview(value, self.max_chars)
            self._runs[run_id] = _Run(step, trace, prompt, parent_id)
            self._last = run_id
            self.started = True
            if kind == "tool":
                detail, prompt = prompt, ""
            elif parent and prompt in (parent.prompt, trace.last_result):
                prompt = ""
            self._timeline.start(step, detail, prompt)
            self._timeline.focus(step)

    def _end(
        self,
        run_id: UUID,
        value: Any = None,
        *,
        error: BaseException | None = None,
        tokens: int | None = None,
        detail: str = "",
    ) -> None:
        with self._lock:
            self._wrappers.pop(run_id, None)
            run = self._runs.pop(run_id, None)
            if run is None:
                return
            step, trace = run.step, run.trace
            elapsed = perf_counter() - step.started
            active = next(reversed(self._runs.values()), None)
            self._timeline.focus(active.step if active else None)
            # graph.stream() raises GeneratorExit when the caller returns after the
            # last step. That is the consumer closing a finished stream, not a failure.
            closed = (
                isinstance(error, GeneratorExit)
                and step.kind == "chain"
                and not self._has_open_descendant(run_id)
            )
            failed = error is not None and not closed
            propagated = failed and step.kind == "chain" and id(error) == trace.last_error
            if failed:
                if not propagated:
                    trace.counts["error"] += 1
                    trace.last_error = id(error)
                result = type(error).__name__
                if not self.metadata_only:
                    result += " · " + clean(str(error), self.max_chars)
            elif detail or self.metadata_only:
                result = detail
            else:
                result = preview(value, self.max_chars) or clean(step.stream, self.max_chars)
            if tokens is not None:
                trace.counts["tokens"] += tokens
            if not failed and step.kind == "chain" and result == trace.last_result:
                result = ""
            if not propagated and (step.depth or result):
                self._timeline.end(
                    step, result, elapsed, tokens, failed=failed, repeat_name=self._last != run_id
                )
            self._last = None
            trace.last_result = result or trace.last_result
            if step.depth == 0:
                self._timeline.finish(trace.summary(), elapsed, failed=failed)

    def _has_open_descendant(self, run_id: UUID) -> bool:
        parents = {run_id}
        while True:
            children = {
                child_id
                for child_id, child in self._runs.items()
                if child.parent_id in parents and child_id not in parents
            }
            if not children:
                return len(parents) > 1
            parents.update(children)

    def on_chain_start(self, serialized: dict | None, inputs: Any, **kwargs: Any) -> None:
        self._begin("chain", serialized, inputs, kwargs)

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, outputs)

    def on_tool_start(self, serialized: dict, input_str: str, **kwargs: Any) -> None:
        inputs = kwargs.get("inputs")
        self._begin("tool", serialized, inputs if inputs is not None else input_str, kwargs)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, output)

    def on_retriever_start(self, serialized: dict | None, query: str, **kwargs: Any) -> None:
        self._begin("search", serialized, query, kwargs)

    def on_retriever_end(self, documents: Sequence, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, detail=_count(len(documents), "document"))

    def on_llm_start(self, serialized: dict, prompts: list[str], **kwargs: Any) -> None:
        self._begin("model", serialized, prompts[0] if prompts else None, kwargs)

    def on_chat_model_start(
        self, serialized: dict, messages: list[list[BaseMessage]], **kwargs: Any
    ) -> None:
        history = messages[0] if messages else []
        prompt = history[-1] if history and history[-1].type == "human" else None
        self._begin("model", serialized, prompt, kwargs, _count(len(history), "message"))

    def on_llm_new_token(self, token: str | list, *, run_id: UUID, **kwargs: Any) -> None:
        if self.metadata_only:
            return
        with self._lock:
            run = self._runs.get(run_id)
            if run and len(run.step.stream) < self.max_chars:
                remaining = self.max_chars - len(run.step.stream)
                chunk = token_text(token)
                if len(chunk) > remaining:
                    chunk = chunk[: remaining - 1] + "…"
                run.step.stream += chunk

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        result, tokens = model_result(response)
        self._end(run_id, result, tokens=tokens)

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, error=error)

    on_tool_error = on_chain_error
    on_llm_error = on_chain_error
    on_retriever_error = on_chain_error


_current: ContextVar[TraceHandler | None] = ContextVar("agentscoop", default=None)
register_configure_hook(_current, inheritable=True, handle_class=TraceHandler)


@contextmanager
def trace(**options: Any) -> Iterator[TraceHandler]:
    """Attach one handler to LangChain runs in the current execution context."""
    handler = TraceHandler(**options)
    token = _current.set(handler)
    try:
        yield handler
    finally:
        _current.reset(token)
        handler.close()
