"""Renderers: normalized events in, display strings out.

Each renderer decides both *whether* an event is worth showing (via
:class:`Verbosity`) and *how* it looks. Returning ``None`` from ``render``
means "drop this event", which is how noise like thinking-token pings stays
out of normal output.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import fields
from enum import IntEnum
from typing import Any, Protocol

from .events import (
    AssistantText,
    Event,
    HookEvent,
    Notice,
    RateLimit,
    Result,
    SessionStart,
    StreamDelta,
    TaskEvent,
    Thinking,
    ToolCall,
    ToolOutput,
    UserText,
)
from .summarize import (
    format_cost,
    format_duration,
    format_timestamp,
    format_tokens,
    terminal_width,
    truncate,
)

__all__ = [
    "Verbosity",
    "Renderer",
    "TextRenderer",
    "MarkdownRenderer",
    "JsonRenderer",
    "Theme",
    "supports_color",
]


class Verbosity(IntEnum):
    """How much of the stream to show.

    QUIET: only the final answer and errors.
    NORMAL: the readable narrative — text, tool calls, outcome.
    VERBOSE: adds thinking, full tool output, tasks, rate limits.
    DEBUG: everything the parser produced, nothing filtered.
    """

    QUIET = 0
    NORMAL = 1
    VERBOSE = 2
    DEBUG = 3


def supports_color(stream: Any = None) -> bool:
    """Whether ANSI color is appropriate for ``stream``.

    Honors the ``NO_COLOR`` and ``FORCE_COLOR`` conventions before falling
    back to a TTY check.
    """
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    stream = stream or sys.stdout
    try:
        return bool(stream.isatty())
    except Exception:
        return False


class Theme:
    """ANSI color codes, or empty strings when color is disabled."""

    _CODES = {
        "reset": "\033[0m",
        "dim": "\033[2m",
        "bold": "\033[1m",
        "italic": "\033[3m",
        "red": "\033[31m",
        "green": "\033[32m",
        "yellow": "\033[33m",
        "blue": "\033[34m",
        "magenta": "\033[35m",
        "cyan": "\033[36m",
        "gray": "\033[90m",
    }

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def __call__(self, text: str, *styles: str) -> str:
        if not self.enabled or not styles:
            return text
        prefix = "".join(self._CODES.get(style, "") for style in styles)
        return f"{prefix}{text}{self._CODES['reset']}" if prefix else text


UNICODE_SYMBOLS = {
    "session": "●",
    "thinking": "✻",
    "tool": "⚒",
    "result_ok": "→",
    "result_err": "✗",
    "assistant": "⏺",
    "user": "▸",
    "task": "◆",
    "hook": "⚑",
    "limit": "◔",
    "done": "✔",
    "failed": "✖",
    "note": "·",
}

ASCII_SYMBOLS = {
    "session": "*",
    "thinking": "~",
    "tool": "$",
    "result_ok": "->",
    "result_err": "!!",
    "assistant": ">",
    "user": "<",
    "task": "#",
    "hook": "^",
    "limit": "%",
    "done": "OK",
    "failed": "XX",
    "note": "-",
}

# Decorative glyphs this library emits outside the symbol table (separators,
# the truncation marker, the Edit arrow). Only these are transliterated under
# ascii_only — non-ASCII inside tool output is passed through untouched.
_ASCII_FALLBACKS = str.maketrans({"·": "-", "→": "->", "…": "...", "│": "|"})

_SEVERITY_STYLE = {
    "debug": ("gray",),
    "info": (),
    "warning": ("yellow",),
    "error": ("red",),
}


class Renderer(Protocol):
    """Anything that turns an event into a display string (or drops it)."""

    def render(self, event: Event) -> str | None: ...


class TextRenderer:
    """Human-readable terminal output, optionally colorized.

    Args:
        verbosity: Filter level; see :class:`Verbosity`.
        color: Force color on/off. ``None`` auto-detects from the stream.
        width: Wrap/truncate width. ``None`` uses the terminal width.
        max_output_lines: Cap on tool-output preview lines at VERBOSE+.
        ascii_only: Use ASCII glyphs for this library's own decorations.
            Non-ASCII inside tool output is left as-is.
        show_ids: Append short tool-use ids, useful when calls interleave.
    """

    def __init__(
        self,
        *,
        verbosity: Verbosity = Verbosity.NORMAL,
        color: bool | None = None,
        width: int | None = None,
        max_output_lines: int = 10,
        ascii_only: bool = False,
        show_ids: bool = False,
    ) -> None:
        self.verbosity = verbosity
        self.theme = Theme(supports_color() if color is None else color)
        self.width = width or terminal_width()
        self.max_output_lines = max_output_lines
        self.ascii_only = ascii_only
        self.symbols = ASCII_SYMBOLS if ascii_only else UNICODE_SYMBOLS
        self.show_ids = show_ids

    # -- helpers -----------------------------------------------------------

    def _indent(self, event: Event) -> str:
        return "  │ " if event.is_nested else ""

    def _preview(self, text: str, limit: int, indent: str) -> list[str]:
        """Indented, truncated tool-output lines — unstyled, so the caller
        can color the whole block without nesting escape sequences."""
        lines = [line for line in text.splitlines() if line.strip()]
        if not lines:
            return []
        shown = lines[:limit]
        body = [
            f"{indent}    " + truncate(line.rstrip(), self.width - len(indent) - 6)
            for line in shown
        ]
        hidden = len(lines) - len(shown)
        if hidden > 0:
            body.append(f"{indent}    … {hidden} more lines")
        return body

    # -- dispatch ----------------------------------------------------------

    def render(self, event: Event) -> str | None:
        handler = getattr(self, f"_render_{event.kind}", None)
        if handler is None:
            return None
        rendered = handler(event)
        if rendered and self.ascii_only:
            rendered = rendered.translate(_ASCII_FALLBACKS)
        return rendered

    def _render_session_start(self, event: SessionStart) -> str | None:
        if self.verbosity < Verbosity.NORMAL:
            return None
        symbol = self.theme(self.symbols["session"], "blue")
        head = f"{symbol} {self.theme('Session', 'bold')} {event.model}"
        bits = [f"{len(event.tools)} tools"]
        if event.permission_mode:
            bits.append(event.permission_mode)
        if event.cwd:
            bits.append(event.cwd.replace(os.path.expanduser("~"), "~"))
        lines = [f"{head}  {self.theme('· ' + ' · '.join(bits), 'gray')}"]

        if self.verbosity >= Verbosity.VERBOSE:
            if event.session_id:
                lines.append(self.theme(f"  session {event.session_id}", "gray"))
            if event.tools:
                lines.append(self.theme(f"  tools: {', '.join(event.tools)}", "gray"))
            if event.mcp_servers:
                lines.append(self.theme(f"  mcp: {len(event.mcp_servers)} server(s)", "gray"))
            if event.cli_version:
                lines.append(self.theme(f"  cli v{event.cli_version}", "gray"))
        return "\n".join(lines)

    def _render_thinking(self, event: Thinking) -> str | None:
        if self.verbosity < Verbosity.VERBOSE:
            return None
        indent = self._indent(event)
        symbol = self.theme(self.symbols["thinking"], "magenta")
        if event.redacted:
            return f"{indent}{symbol} {self.theme('Thinking (redacted)', 'gray', 'italic')}"
        header = f"{indent}{symbol} {self.theme('Thinking', 'magenta')}"
        body = self._preview(event.text, self.max_output_lines * 2, indent)
        return "\n".join([header, *[self.theme(line, "gray") for line in body]])

    def _render_assistant_text(self, event: AssistantText) -> str | None:
        # At QUIET the answer comes from the Result event, so intermediate
        # prose would just duplicate it.
        if self.verbosity <= Verbosity.QUIET:
            return None
        indent = self._indent(event)
        symbol = self.theme(self.symbols["assistant"], "green")
        text = event.text.strip()
        lines = text.splitlines()
        head = f"{indent}{symbol} {lines[0]}"
        rest = [f"{indent}  {line}" for line in lines[1:]]
        return "\n".join([head, *rest])

    def _render_user_text(self, event: UserText) -> str | None:
        if self.verbosity < Verbosity.VERBOSE:
            return None
        indent = self._indent(event)
        symbol = self.theme(self.symbols["user"], "cyan")
        return f"{indent}{symbol} {truncate(event.text.strip(), self.width - 4)}"

    def _render_tool_call(self, event: ToolCall) -> str | None:
        if self.verbosity < Verbosity.NORMAL:
            return None
        indent = self._indent(event)
        symbol = self.theme(self.symbols["tool"], "yellow")
        name = self.theme(event.name, "bold")
        if event.server_side:
            name += self.theme(" (server)", "gray")
        line = f"{indent}{symbol} {name}"
        if event.summary:
            line += f"  {self.theme(event.summary, 'cyan')}"
        if self.show_ids and event.tool_id:
            line += self.theme(f"  [{event.tool_id[-6:]}]", "gray")
        return line

    def _render_tool_output(self, event: ToolOutput) -> str | None:
        if self.verbosity < Verbosity.NORMAL:
            return None
        # At NORMAL, successful output collapses to a single line; only
        # failures are worth more room.
        if self.verbosity == Verbosity.NORMAL:
            limit = 3 if event.is_error else 1
        elif self.verbosity == Verbosity.VERBOSE:
            limit = self.max_output_lines
        else:
            limit = self.max_output_lines * 3

        indent = self._indent(event)
        content = event.content.strip()
        if not content:
            if not event.is_error:
                return None
            content = "(no output)"

        marker_key = "result_err" if event.is_error else "result_ok"
        marker = self.theme(self.symbols[marker_key], "red" if event.is_error else "gray")
        lines = [line for line in content.splitlines() if line.strip()]

        style = "red" if event.is_error else "gray"

        # One line, or a one-line budget: keep it beside the marker rather
        # than spending three lines on a single line of output.
        if len(lines) <= 1 or limit <= 1:
            extra = f"  (+{len(lines) - 1} lines)" if len(lines) > 1 else ""
            body = truncate(lines[0] if lines else "", self.width - len(indent) - 6 - len(extra))
            return f"{indent}  {marker} {self.theme(body + extra, style)}"

        head = f"{indent}  {marker}"
        if event.name and self.verbosity >= Verbosity.VERBOSE:
            head += f" {self.theme(event.name, 'gray')}"
        preview = [self.theme(line, style) for line in self._preview(content, limit, indent)]
        return "\n".join([head, *preview])

    def _render_task(self, event: TaskEvent) -> str | None:
        if self.verbosity < Verbosity.VERBOSE:
            return None
        symbol = self.theme(self.symbols["task"], "blue")
        label = event.description or event.summary or event.task_id
        status = f" [{event.status}]" if event.status else ""
        styles = _SEVERITY_STYLE.get(event.severity, ())
        return f"{symbol} {self.theme(f'task {event.phase}{status}', *styles)}  {truncate(label, self.width - 20)}"

    def _render_hook(self, event: HookEvent) -> str | None:
        if self.verbosity < Verbosity.VERBOSE and event.severity != "error":
            return None
        symbol = self.theme(self.symbols["hook"], "magenta")
        detail = event.output or (event.outcome or "")
        code = f" exit={event.exit_code}" if event.exit_code not in (None, 0) else ""
        styles = _SEVERITY_STYLE.get(event.severity, ())
        line = f"{symbol} {self.theme(f'{event.hook_event_name} {event.phase}{code}', *styles)}"
        return f"{line}  {truncate(detail, self.width - 30)}" if detail else line

    def _render_rate_limit(self, event: RateLimit) -> str | None:
        # An 'allowed' ping is routine; a warning or rejection is not.
        if event.severity == "debug" and self.verbosity < Verbosity.VERBOSE:
            return None
        symbol = self.theme(self.symbols["limit"], "yellow")
        bits = [event.status]
        if event.limit_type:
            bits.append(event.limit_type)
        if event.utilization is not None:
            bits.append(f"{event.utilization * 100:.0f}% used")
        if event.resets_at:
            bits.append(f"resets {format_timestamp(event.resets_at)}")
        styles = _SEVERITY_STYLE.get(event.severity, ())
        return f"{symbol} {self.theme('rate limit: ' + ' · '.join(bits), *styles)}"

    def _render_stream_delta(self, event: StreamDelta) -> str | None:
        if self.verbosity < Verbosity.DEBUG:
            return None
        return self.theme(f"{self.symbols['note']} stream {event.event_type} {event.text!r}", "gray")

    def _render_notice(self, event: Notice) -> str | None:
        if event.severity == "debug" and self.verbosity < Verbosity.DEBUG:
            return None
        if self.verbosity < Verbosity.VERBOSE and event.severity == "info":
            return None
        symbol = self.symbols["note"]
        styles = _SEVERITY_STYLE.get(event.severity, ("gray",))
        text = f"{symbol} {event.subtype}"
        if event.detail:
            text += f": {truncate(event.detail, self.width - 20)}"
        return self.theme(text, *styles)

    def _render_result(self, event: Result) -> str | None:
        if self.verbosity <= Verbosity.QUIET:
            if event.is_error:
                return self.theme(f"error: {event.text or event.subtype}", "red")
            return event.text or None

        usage = event.usage or {}
        bits = [
            format_duration(event.duration_ms),
            f"{event.num_turns} turns",
            format_cost(event.total_cost_usd),
            f"{format_tokens(usage.get('input_tokens'))} in",
            f"{format_tokens(usage.get('output_tokens'))} out",
        ]
        cache_read = usage.get("cache_read_input_tokens")
        if cache_read:
            bits.append(f"{format_tokens(cache_read)} cached")

        if event.is_error:
            symbol = self.theme(self.symbols["failed"], "red")
            head = f"{symbol} {self.theme('Failed', 'red', 'bold')} ({event.subtype})"
        else:
            symbol = self.theme(self.symbols["done"], "green")
            head = f"{symbol} {self.theme('Done', 'green', 'bold')}"

        lines = [f"{head}  {self.theme(' · '.join(bits), 'gray')}"]

        if event.api_error_status:
            lines.append(self.theme(f"  HTTP {event.api_error_status}", "red"))
        for error in event.errors:
            lines.append(self.theme(f"  error: {error}", "red"))
        if event.permission_denials:
            lines.append(
                self.theme(f"  {len(event.permission_denials)} permission denial(s)", "yellow")
            )
        if event.terminal_reason and event.terminal_reason != "completed":
            lines.append(self.theme(f"  terminated: {event.terminal_reason}", "yellow"))

        if self.verbosity >= Verbosity.VERBOSE and event.model_usage:
            for model, stats in event.model_usage.items():
                if not isinstance(stats, dict):
                    continue
                lines.append(
                    self.theme(
                        f"  {model}: {format_tokens(stats.get('inputTokens'))} in / "
                        f"{format_tokens(stats.get('outputTokens'))} out / "
                        f"{format_cost(stats.get('costUSD'))}",
                        "gray",
                    )
                )
        return "\n".join(lines)


class MarkdownRenderer:
    """Markdown output — for logs, PR comments, or transcripts on disk."""

    def __init__(
        self, *, verbosity: Verbosity = Verbosity.NORMAL, max_output_lines: int = 10
    ) -> None:
        self.verbosity = verbosity
        self.max_output_lines = max_output_lines

    def render(self, event: Event) -> str | None:
        if isinstance(event, SessionStart):
            return (
                f"## Session\n\n- **Model:** {event.model}\n"
                f"- **Working dir:** `{event.cwd}`\n"
                f"- **Tools:** {len(event.tools)}\n"
                f"- **Permission mode:** {event.permission_mode}"
            )
        if isinstance(event, AssistantText):
            return event.text.strip()
        if isinstance(event, UserText) and self.verbosity >= Verbosity.VERBOSE:
            return f"> {event.text.strip()}"
        if isinstance(event, Thinking) and self.verbosity >= Verbosity.VERBOSE:
            return f"<!-- thinking: {'redacted' if event.redacted else event.text} -->"
        if isinstance(event, ToolCall):
            return f"**`{event.name}`** — {event.summary}" if event.summary else f"**`{event.name}`**"
        if isinstance(event, ToolOutput):
            if self.verbosity < Verbosity.VERBOSE and not event.is_error:
                return None
            body = "\n".join(event.content.splitlines()[: self.max_output_lines]).strip()
            if not body:
                return None
            label = "error" if event.is_error else "output"
            return f"<details><summary>{label}</summary>\n\n```\n{body}\n```\n\n</details>"
        if isinstance(event, Result):
            status = "❌ Failed" if event.is_error else "✅ Done"
            usage = event.usage or {}
            return (
                f"---\n\n**{status}** — {format_duration(event.duration_ms)}, "
                f"{event.num_turns} turns, {format_cost(event.total_cost_usd)}, "
                f"{format_tokens(usage.get('input_tokens'))} in / "
                f"{format_tokens(usage.get('output_tokens'))} out"
            )
        return None


class JsonRenderer:
    """One JSON object per event — for piping into jq or a log pipeline."""

    def __init__(self, *, verbosity: Verbosity = Verbosity.DEBUG, include_raw: bool = False) -> None:
        self.verbosity = verbosity
        self.include_raw = include_raw

    def render(self, event: Event) -> str | None:
        # Built field-by-field rather than with asdict(): `raw` holds arbitrary
        # SDK objects that asdict() would try to deep-copy.
        payload: dict[str, Any] = {
            f.name: getattr(event, f.name) for f in fields(event) if f.name != "raw"
        }
        if self.include_raw:
            payload["raw"] = repr(event.raw)
        return json.dumps(payload, default=str, ensure_ascii=False)
