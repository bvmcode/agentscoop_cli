"""Exercise the CLI across a real process boundary, with both streams piped."""

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent


def cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("LANGCHAIN_", "LANGSMITH_"))
        and key not in {"FORCE_COLOR", "NO_COLOR"}
    }
    return subprocess.run(
        [sys.executable, "-m", "agentscoop", *args],
        capture_output=True,
        text=True,
        env={**env, "COLUMNS": "100"},
        timeout=20,
    )


def test_demo_traces_tools_without_terminal_escapes():
    result = cli("demo", "--fast")
    assert result.returncode == 0, result.stderr
    assert "cloud_cover" in result.stderr
    assert "moonset" in result.stderr
    assert "\x1b" not in result.stderr


def test_run_preserves_script_imports_arguments_callbacks_and_stdout(tmp_path):
    (tmp_path / "sibling.py").write_text("PREFIX = 'hello'\n")
    script = tmp_path / "my agent.py"
    script.write_text(
        dedent("""\
        import asyncio
        import sys
        from sibling import PREFIX
        from langchain_core.callbacks import BaseCallbackHandler
        from langchain_core.runnables import chain

        class Listener(BaseCallbackHandler):
            def on_chain_end(self, outputs, **kwargs):
                print("observed", outputs)

        @chain
        def greet(name):
            return f"{PREFIX} {name}"

        @chain
        async def shout(text):
            return text.upper()

        if __name__ == "__main__":
            assert sys.argv[1:] == ["--help", "Ada Lovelace"]
            greeting = greet.invoke(sys.argv[2], config={"callbacks": [Listener()]})
            print(asyncio.run(shout.ainvoke(greeting)))
        """)
    )
    result = cli("run", "--no-color", script, "--help", "Ada Lovelace")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "observed hello Ada Lovelace\nHELLO ADA LOVELACE\n"
    assert "greet" in result.stderr and "shout" in result.stderr
    assert "Ada Lovelace" in result.stderr
    assert "\x1b" not in result.stderr


def test_metadata_only_hides_payloads_and_preserves_exit_code(tmp_path):
    script = tmp_path / "private.py"
    script.write_text(
        dedent("""\
        from langchain_core.runnables import chain

        @chain
        def lookup(query):
            return "private answer"

        lookup.invoke("private question")
        raise SystemExit(23)
        """)
    )
    result = cli("run", "--metadata-only", script)
    assert result.returncode == 23, result.stderr
    assert "lookup" in result.stderr
    assert "private question" not in result.stderr
    assert "private answer" not in result.stderr


def test_missing_script_is_a_usage_error(tmp_path):
    result = cli("run", tmp_path / "missing.py")
    assert result.returncode == 2, result.stderr
    assert "missing.py" in result.stderr
    assert "Traceback" not in result.stderr


def test_module_target_and_forced_color(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "example_agent.py").write_text(
        "from langchain_core.runnables import RunnableLambda\n"
        "print(RunnableLambda(str.upper, name='shout').invoke('hey'))\n"
    )
    result = cli("run", "--color", "-m", "example_agent")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "HEY\n"
    assert "shout" in result.stderr
    assert "\x1b[" in result.stderr
    assert "\x1b[?25l" not in result.stderr
