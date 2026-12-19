"""Rendering and callback behavior, using real LangChain objects where possible."""

from io import StringIO
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, Generation, LLMResult
from langchain_core.runnables import RunnableLambda
from rich.console import Console
from rich.text import Text

from agentscoop import TraceHandler, trace
from agentscoop.demo import run_demo


@pytest.fixture(autouse=True)
def _terminal_env(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")


def terminal(width=90, color=False):
    return Console(
        file=StringIO(),
        width=width,
        force_terminal=color,
        force_interactive=color,
        color_system="truecolor" if color else None,
        no_color=not color,
    )


def test_live_trace_streams_before_end_and_restores_cursor():
    console = terminal(color=True)
    model = uuid4()
    with trace(console=console) as handler:
        handler.on_chat_model_start({}, [[HumanMessage("test")]], name="local-model", run_id=model)
        assert "local-model" in console.file.getvalue()
        handler.on_llm_new_token("first ", run_id=model)
        handler.on_llm_new_token([{"type": "text", "text": "word"}], run_id=model)
        # Force one frame without a real-time sleep.
        handler._timeline.live.refresh()
        output = console.file.getvalue()
        assert "first word" in output
        assert "\x1b[38;2;" in output
        assert "\x1b[?25l" in output
    assert "\x1b[?25h" in console.file.getvalue()


@pytest.mark.parametrize("width", [40, 58, 80, 120])
def test_demo_wraps_and_aggregates_once(width):
    console = terminal(width)
    with trace(console=console) as handler:
        run_demo(callbacks=[handler], delay=0)
    output = console.file.getvalue()
    assert all(len(line) <= width for line in output.splitlines())
    assert output.count("AgentScoop") == 1
    assert output.count("Try Pine Ridge") == 1
    assert "156 tokens" in output
    assert output.count("TOOL") == 2
    assert output.count("MODEL") == 2
    assert "\x1b" not in output


def test_trace_is_scoped_and_forwards_exceptions():
    console = terminal()
    task = RunnableLambda(int, name="parse")
    with pytest.raises(ValueError), trace(console=console):
        task.invoke("not a number")
    output = console.file.getvalue()
    assert "ValueError" in output
    assert "Failed" in output
    assert task.invoke("42") == 42
    assert console.file.getvalue() == output


def test_parallel_tools_and_propagated_error():
    console = terminal()
    root, first, second, wrapper = (uuid4() for _ in range(4))
    handler = TraceHandler(console=console)
    handler.on_chain_start(None, {}, name="agent", run_id=root)
    handler.on_chain_start(
        None,
        "internal",
        name="tools",
        metadata={"ls_integration": "langchain_create_agent", "langgraph_node": "tools"},
        parent_run_id=root,
        run_id=wrapper,
    )
    handler.on_tool_start({"name": "clouds"}, "a", run_id=first, parent_run_id=wrapper)
    handler.on_tool_start({"name": "moon"}, "b", run_id=second, parent_run_id=root)
    assert "clouds" in console.file.getvalue() and "moon" in console.file.getvalue()
    handler.on_tool_end("early", run_id=second)
    exc = ValueError("bad data")
    handler.on_tool_error(exc, run_id=first)
    handler.on_chain_error(exc, run_id=wrapper)
    handler.on_chain_error(exc, run_id=root)
    output = console.file.getvalue()
    assert "internal" not in output
    assert "clouds  ValueError" in output
    assert output.count("bad data") == 1
    assert "2 tools" in output and "1 error" in output and "Failed" in output
    assert "Done" not in output


def test_finished_stream_close_is_not_a_failure():
    console = terminal()
    root, policy = uuid4(), uuid4()
    handler = TraceHandler(console=console)
    handler.on_chain_start(None, {"claim": "synthetic"}, name="LangGraph", run_id=root)
    handler.on_chain_start(None, {}, name="policy", parent_run_id=root, run_id=policy)
    handler.on_chain_end({"route": "review"}, run_id=policy)
    handler.on_chain_error(GeneratorExit(), run_id=root)
    output = console.file.getvalue()
    assert "policy" in output and "route=review" in output
    assert "Done" in output
    assert "Failed" not in output and "GeneratorExit" not in output


def test_abandoned_stream_stays_a_failure():
    console = terminal()
    root, model = uuid4(), uuid4()
    handler = TraceHandler(console=console)
    handler.on_chain_start(None, {}, name="LangGraph", run_id=root)
    handler.on_chat_model_start(
        {}, [[HumanMessage("in progress")]], name="local", parent_run_id=root, run_id=model
    )
    handler.on_chain_error(GeneratorExit(), run_id=root)
    output = console.file.getvalue()
    assert "GeneratorExit" in output and "Failed" in output and "1 error" in output


def test_metadata_mode_omits_content_even_with_tokens_and_errors():
    console = terminal(color=True)
    model, tool = uuid4(), uuid4()
    with trace(console=console, metadata_only=True) as handler:
        handler.on_llm_start({}, ["hidden input"], run_id=model)
        handler.on_llm_new_token("hidden token", run_id=model)
        handler._timeline.live.refresh()
        response = LLMResult(
            generations=[[Generation(text="hidden output")]],
            llm_output={"token_usage": {"total_tokens": 42}},
        )
        handler.on_llm_end(response, run_id=model)
        handler.on_tool_start({"name": "lookup"}, "hidden args", run_id=tool)
        handler.on_tool_error(RuntimeError("hidden message"), run_id=tool)
    output = Text.from_ansi(console.file.getvalue()).plain
    assert "42 tokens" in output and "RuntimeError" in output
    assert "hidden" not in output


def test_retriever_and_chat_metadata():
    console = terminal()
    handler = TraceHandler(console=console)
    search, chat = uuid4(), uuid4()
    handler.on_retriever_start(None, "What is a nova?", name="science", run_id=search)
    handler.on_retriever_end([object(), object()], run_id=search)
    handler.on_chat_model_start({}, [[]], run_id=chat, metadata={"ls_model_name": "sky"})
    response = LLMResult(generations=[[ChatGeneration(message=AIMessage("a stellar explosion"))]])
    handler.on_llm_end(response, run_id=chat)
    output = console.file.getvalue()
    assert "science" in output and "2 documents" in output
    assert "sky" in output and "a stellar explosion" in output


def test_untrusted_output_is_literal_bounded_and_single_line():
    console = terminal()
    handler = TraceHandler(console=console, max_chars=30)
    tool = uuid4()
    handler.on_tool_start(
        {"name": "[red]visible[/red]"},
        "raw fallback",
        inputs={"api_key": "private", "x": "ok"},
        run_id=tool,
    )
    handler.on_tool_end("\x1b[2Jline 1\nline 2 " + "x" * 200, run_id=tool)
    output = console.file.getvalue()
    assert "[red]visible[/red]" in output
    assert "private" not in output and "raw fallback" not in output
    assert "line 1 line 2" in output and "…" in output
    assert "\x1b" not in output and "x" * 30 not in output
