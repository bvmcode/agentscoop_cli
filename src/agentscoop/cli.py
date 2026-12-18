"""The agentscoop console entry point."""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from importlib.metadata import version
from pathlib import Path

from rich.console import Console
from rich.text import Text

from .terminal import CYAN
from .tracer import trace


class _Parser(argparse.ArgumentParser):
    def print_help(self, file=None) -> None:
        console = Console(file=file)
        if not console.color_system or console.no_color:
            return super().print_help(file)
        console.print(Text.assemble(("◆  ", CYAN), ("Agent", "bold"), ("Scoop", f"bold {CYAN}")))
        help_text = Text(self.format_help())
        help_text.highlight_regex(r"(?m)^[a-z ]+:", f"bold {CYAN}")
        help_text.highlight_regex(r"(?<!\S)--?[\w-]+", "#b397ff")
        help_text.highlight_regex(r"\b(?:demo|run)\b", "bold")
        console.print(help_text, end="")


def _parser() -> argparse.ArgumentParser:
    options = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    color = options.add_mutually_exclusive_group()
    color.add_argument("--color", action="store_true", help="force ANSI colors")
    color.add_argument("--no-color", action="store_true", help="disable color and animation")
    options.add_argument("--no-live", action="store_true", help="skip the animated status line")
    options.add_argument(
        "--metadata-only", action="store_true", help="hide inputs, outputs and error messages"
    )
    options.add_argument(
        "--max-chars", type=int, metavar="N", help="limit each value preview (default: 180)"
    )
    parser = _Parser(
        prog="agentscoop",
        usage="%(prog)s [options] {demo,run} ...",
        description="Follow LangChain agents in your terminal, one step at a time.",
        parents=[options],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  agentscoop demo
  agentscoop run my_agent.py --topic stars
  agentscoop run --metadata-only -m my_package.agent""",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('agentscoop-cli')}"
    )
    commands = parser.add_subparsers(dest="command", title="commands", metavar="{demo,run}")
    demo = commands.add_parser("demo", parents=[options], help="watch an offline stargazing agent")
    demo.add_argument("--fast", action="store_true", help="skip simulated latency")
    run = commands.add_parser(
        "run",
        parents=[options],
        help="trace a Python file or module",
        description="Run in the current Python environment. Traces go to stderr.",
    )
    run.add_argument("-m", action="store_true", help="run an importable module instead of a file")
    run.add_argument("target", help="script path or module name")
    run.add_argument("args", nargs=argparse.REMAINDER, help="arguments passed on to the agent")
    return parser


def _run(args: argparse.Namespace) -> None:
    # Mirror python script.py / python -m, including imports relative to the script.
    argv, path = sys.argv, sys.path
    sys.argv = [args.target, *args.args]
    directory = Path.cwd() if args.m else Path(args.target).resolve().parent
    sys.path = [str(directory), *path[1:]]
    try:
        if args.m:
            runpy.run_module(args.target, run_name="__main__", alter_sys=True)
        else:
            runpy.run_path(args.target, run_name="__main__")
    finally:
        sys.argv, sys.path = argv, path


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "run" and not args.m and not Path(args.target).is_file():
        parser.error(f"script not found: {args.target}")
    max_chars = getattr(args, "max_chars", 180)
    if max_chars < 1:
        parser.error("--max-chars must be positive")
    force = getattr(args, "color", False)
    plain = getattr(args, "no_color", False) or (not force and "NO_COLOR" in os.environ)
    console = Console(
        stderr=True,
        color_system=None if plain else "truecolor" if force else "auto",
        no_color=plain,
        force_terminal=True if force else None,
        force_interactive=False if not sys.stderr.isatty() else None,
    )
    try:
        with trace(
            console=console,
            metadata_only=getattr(args, "metadata_only", False),
            max_chars=max_chars,
            live=not getattr(args, "no_live", False),
        ) as handler:
            if args.command == "demo":
                from .demo import run_demo

                run_demo(delay=0 if args.fast else 1)
            else:
                _run(args)
            if not handler.started:
                console.print(Text("AgentScoop observed no LangChain runs.", style="yellow"))
    except KeyboardInterrupt:
        return 130
    return 0
