"""Rich rendering for an append-only timeline and one transient activity row."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from rich.console import Console
from rich.live import Live
from rich.spinner import Spinner
from rich.text import Text

from .preview import clean

CYAN = "#22d3ee"
GREEN = "#34d399"
RED = "#fb7185"
MUTED = "#8996ac"
RAIL = "#566782"
COLORS = {"chain": CYAN, "model": "#b397ff", "tool": "#fbbf24", "search": "#60a5fa"}


def duration(seconds: float) -> str:
    if seconds < 0.001:
        return "<1 ms"
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    return f"{seconds:.2f} s"


@dataclass
class Step:
    kind: str
    name: str
    depth: int
    started: float
    stream: str = ""


class Timeline:
    def __init__(self, console: Console, live: bool):
        self.console = console
        self.active: Step | None = None
        self.spinner = Spinner("dots", style=CYAN)
        self.live = None
        if live and console.is_interactive and console.color_system and not console.no_color:
            self.live = Live(
                console=console,
                get_renderable=self._activity,
                refresh_per_second=12,
                transient=True,
                redirect_stdout=False,
                redirect_stderr=False,
            )

    @property
    def width(self) -> int:
        return min(self.console.width, 100)

    def _rail(self, step: Step, branch: str = "│  ") -> Text:
        depth = min(max(0, step.depth - 1), self.width // 10)
        return Text.assemble(("  " + "│  " * depth + branch, RAIL))

    def _row(self, prefix: Text, body: Text, right: str = "", indent: int = 0) -> None:
        """Wrap at the message column, keeping timing information right aligned."""
        space = max(1, self.width - prefix.cell_len - 2)
        # If a short result needs two lines, reserve room for timing on both.
        # This keeps the second line from being just a dangling word or timestamp.
        available = space - len(right) - 3
        if right and available >= 28 and body.cell_len <= 2 * available:
            space_for_body = available
        else:
            space_for_body = space
        lines = body.wrap(self.console, space_for_body, overflow="fold")
        for line in lines:
            line.rstrip()
        if right:
            if lines[-1].cell_len + len(right) + 3 > space:
                lines.append(Text())
            lines[-1].pad_right(max(0, space - lines[-1].cell_len - len(right)))
            lines[-1].append(right, MUTED)
        rail = prefix.plain[:-indent] if indent else prefix.plain
        rail = rail.translate(str.maketrans("├╭╰─", "││  "))
        hang = Text.assemble((rail, RAIL), " " * indent)
        for i, line in enumerate(lines):
            self.console.print((hang if i else prefix) + line, highlight=False)

    def _activity(self) -> Text:
        step = self.active
        if not step:
            return Text()
        elapsed = duration(perf_counter() - step.started)
        line = self._rail(step)
        line.append(self.spinner.render(self.console.get_time()))
        line.append("  ")
        if step.stream:
            line.append(clean(step.stream, self.width) + "▏", COLORS[step.kind])
        else:
            line.append(f"{step.name}  ·  {elapsed}", MUTED)
        line.truncate(max(1, self.width - 2), overflow="ellipsis")
        return line

    def focus(self, step: Step | None) -> None:
        self.active = step
        if self.live:
            if step is None:
                self.live.stop()
            elif not self.live.is_started:
                self.live.start(refresh=True)

    def start(self, step: Step, detail: str, prompt: str) -> None:
        if step.depth == 0:
            title = Text.assemble(("  ◆  ", CYAN), ("Agent", "bold"), ("Scoop", f"bold {CYAN}"))
            label = "LANGCHAIN" if self.width >= 40 else ""
            rule = "─" * max(0, self.width - title.cell_len - len(label) - 6)
            title.append(f"  {rule}  ", RAIL)
            title.append(label, f"bold {MUTED}")
            self.console.print()
            self.console.print(title)
        elif self.width >= 58:
            self.console.print(self._rail(step, "│"))
        kind = step.kind.upper().ljust(8 if self.width >= 58 else 7)
        body = Text.assemble((kind, f"bold {COLORS[step.kind]}"), (step.name, "bold"))
        if detail:
            body.append("  ·  ", RAIL)
            body.append(detail, MUTED)
        self._row(self._rail(step, "├─ " if step.depth else "╭─ "), body)
        if prompt:
            self._row(self._rail(step).append("›  ", CYAN), Text(prompt), indent=3)

    def end(
        self,
        step: Step,
        result: str,
        elapsed: float,
        tokens: int | None,
        *,
        failed: bool,
        repeat_name: bool,
    ) -> None:
        prefix = self._rail(step).append(
            "✗  " if failed else "✓  ", f"bold {RED if failed else GREEN}"
        )
        body = Text()
        if repeat_name:
            body.append(step.name + "  ", "bold default")
        body.append(result or "Done", RED if failed else "")
        timing = duration(elapsed)
        if tokens is not None:
            unit = "token" if tokens == 1 else "tokens"
            timing = f"{tokens:,} {unit}  ·  {timing}"
        self._row(prefix, body, timing, indent=3)

    def finish(self, stats: list[str], elapsed: float, *, failed: bool) -> None:
        status = Text.assemble(("Failed" if failed else "Done", f"bold {RED if failed else GREEN}"))
        timing = duration(elapsed)
        summary = "  ·  ".join(stats)
        if summary and status.cell_len + len(summary) + len(timing) + 13 <= self.width:
            status.append("   " + summary, "default")
            summary = ""
        self.console.print(Text("  │", RAIL))
        self._row(Text.assemble(("  ╰─ ", RAIL)), status, timing)
        if summary:
            line = ""
            for stat in stats:
                if line and len(line) + len(stat) + 10 > self.width:
                    self.console.print(Text("     " + line))
                    line = ""
                line = f"{line} · {stat}" if line else stat
            self.console.print(Text("     " + line))
        self.console.print()
