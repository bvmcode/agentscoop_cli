# AgentScoop

Follow a LangChain agent in your terminal as it decides which tools to call, runs them, and streams its answer. Each step shows its duration. The summary includes token counts when the model reports them.

![AgentScoop tracing two model calls and two tools in the stargazing demo](docs/demo.png)

## Try it locally

With [uv](https://docs.astral.sh/uv/) installed, run this from the repository.

```sh
uv run agentscoop demo
```

The [sample agent](src/agentscoop/demo.py) asks a local chat model to choose a time for stargazing. It calls two LangChain tools for cloud cover and moonset, then streams a recommendation. The data, latency, and token counts are simulated. No provider account or API key is needed. Use `demo --fast` to skip the delays.

## Trace your own agent

Run AgentScoop **in the same Python environment as your agent**. In your agent's uv project, substitute the path to this checkout. Python 3.10+ and LangChain Core 1.x are supported.

```sh
uv add --dev /path/to/agentscoop_cli
uv run agentscoop run agent.py --topic stars
uv run agentscoop run -m my_package.agent
```

To try it once without editing your agent project's dependencies, use `uv run --with /path/to/agentscoop_cli agentscoop run agent.py`.

The launcher enables LangChain callbacks for the current execution context. It runs your file or module as `__main__`, passing through arguments after the target. Existing callbacks and script exit codes are preserved. Only launch code you trust. New processes and manually created threads may need their own callback.

The trace goes to **stderr**, so you can pipe or save the agent's stdout independently.

```sh
uv run agentscoop run --metadata-only agent.py > result.txt
uv run agentscoop run --max-chars 100 agent.py 2> trace.log
```

| Option | Effect |
| --- | --- |
| `--metadata-only` | Hide trace inputs, outputs, streamed text, and error messages. Keep names, error types, timing, and counts. |
| `--max-chars N` | Limit each value preview to N characters. Defaults to 180. |
| `--no-live` | Keep the timeline and disable the spinner and streaming preview. Useful for scripts with their own interactive UI. |
| `--no-color` | Disable ANSI colors and animation. Also honors `NO_COLOR`. |
| `--color` | Force ANSI colors, including when capturing a trace. |

Put these options before the script or module name. When redirected, the trace is a plain, line-by-line log by default. Concurrent operations can interleave. AgentScoop uses LangChain run IDs to associate results and timings with the correct calls.

**Privacy** — By default, previews can contain sensitive data. Use `--metadata-only` for sensitive runs. This controls AgentScoop's output only. Your script can still print data, raise exceptions with tracebacks, or send its own telemetry.

## Attach in Python

Trace a block without changing individual calls.

```python
from agentscoop import trace
from agentscoop.demo import run_demo

with trace(max_chars=120):
    answer = run_demo()
```

Or pass the callback to a specific LangChain runnable. The same handler supports `invoke`, `ainvoke`, `stream`, and `astream`.

```python
from agentscoop import TraceHandler

handler = TraceHandler(metadata_only=True)
try:
    result = agent.invoke(inputs, config={"callbacks": [handler]})
finally:
    handler.close()
```

## Install the command or build a wheel

For an isolated command on your PATH, run these commands from the checkout.

```sh
uv tool install .
agentscoop demo
```

An isolated tool has its own environment. Use the project installation above when an agent needs additional packages such as a model provider.

```sh
uv sync --locked
uv run ruff check
uv run ruff format --check
uv run pytest
uv build
```

The wheel and source distribution appear in `dist/`. You can install a local wheel in another project with `uv add --dev /path/to/agentscoop_cli-0.1.0-py3-none-any.whl`.
