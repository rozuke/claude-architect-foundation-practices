"""Turning argument dicts and raw values into short human-readable strings.

Two jobs live here: per-tool argument summarizers (``Bash`` should read as
its command, not as ``{'command': ..., 'description': ...}``) and the small
formatting helpers for durations, costs, and token counts.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from datetime import datetime
from typing import Any

__all__ = [
    "summarize_tool_input",
    "summarize_tool_result",
    "register_tool_summarizer",
    "format_duration",
    "format_cost",
    "format_tokens",
    "format_timestamp",
    "truncate",
    "collapse",
    "terminal_width",
]


def terminal_width(default: int = 100) -> int:
    """Usable output width, clamped to something readable."""
    width = shutil.get_terminal_size((default, 24)).columns
    return max(60, min(width, 160))


def collapse(text: str) -> str:
    """Flatten whitespace so a value fits on one line."""
    return " ".join(str(text).split())


def truncate(text: str, limit: int, marker: str = "…") -> str:
    """Cut ``text`` to ``limit`` characters, appending ``marker`` if cut."""
    if limit <= 0 or len(text) <= limit:
        return text
    return text[: max(0, limit - len(marker))].rstrip() + marker


def format_duration(ms: float | None) -> str:
    """``15092`` -> ``15.1s``; ``95000`` -> ``1m35s``."""
    if ms is None:
        return "?"
    seconds = ms / 1000
    if seconds < 1:
        return f"{ms:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def format_cost(usd: float | None) -> str:
    """Cost with enough precision to stay non-zero for cheap runs."""
    if usd is None:
        return "n/a"
    if usd == 0:
        return "$0"
    if usd < 0.01:
        return f"${usd:.4f}"
    return f"${usd:.2f}"


def format_tokens(count: float | None) -> str:
    """``16853`` -> ``16.9k``."""
    if count is None:
        return "0"
    count = int(count)
    if count < 1000:
        return str(count)
    if count < 1_000_000:
        return f"{count / 1000:.1f}k".replace(".0k", "k")
    return f"{count / 1_000_000:.1f}M".replace(".0M", "M")


def format_timestamp(epoch: int | float | None) -> str:
    """Unix seconds -> local ``YYYY-MM-DD HH:MM``."""
    if not epoch:
        return "unknown"
    try:
        return datetime.fromtimestamp(float(epoch)).strftime("%Y-%m-%d %H:%M")
    except (OverflowError, OSError, ValueError):
        return str(epoch)


def _shorten_path(path: str, keep: int = 2) -> str:
    """Keep the last ``keep`` path segments, so long absolute paths stay legible."""
    parts = str(path).rstrip("/").split("/")
    if len(parts) <= keep:
        return str(path)
    return ".../" + "/".join(parts[-keep:])


# --- per-tool summarizers -------------------------------------------------
#
# Each takes the tool's raw input dict and returns a one-line summary. Falling
# through to None means "use the generic key=value summary".

Summarizer = Callable[[dict[str, Any]], str | None]


def _bash(inp: dict[str, Any]) -> str | None:
    command = collapse(inp.get("command", ""))
    if not command:
        return None
    if inp.get("run_in_background"):
        command += "  [background]"
    return command


def _read(inp: dict[str, Any]) -> str | None:
    path = inp.get("file_path")
    if not path:
        return None
    span = ""
    offset, limit = inp.get("offset"), inp.get("limit")
    if offset or limit:
        start = int(offset or 1)
        span = f" (lines {start}-{start + int(limit) - 1})" if limit else f" (from line {start})"
    return f"{_shorten_path(path)}{span}"


def _write(inp: dict[str, Any]) -> str | None:
    path = inp.get("file_path")
    if not path:
        return None
    lines = str(inp.get("content", "")).count("\n") + 1
    return f"{_shorten_path(path)} ({lines} lines)"


def _edit(inp: dict[str, Any]) -> str | None:
    path = inp.get("file_path")
    if not path:
        return None
    old = truncate(collapse(inp.get("old_string", "")), 34)
    new = truncate(collapse(inp.get("new_string", "")), 34)
    scope = " (all)" if inp.get("replace_all") else ""
    return f"{_shorten_path(path)}{scope} {old!r} → {new!r}"


def _glob(inp: dict[str, Any]) -> str | None:
    pattern = inp.get("pattern")
    if not pattern:
        return None
    path = inp.get("path")
    return f"{pattern}" + (f" in {_shorten_path(path)}" if path else "")


def _grep(inp: dict[str, Any]) -> str | None:
    pattern = inp.get("pattern")
    if not pattern:
        return None
    parts = [repr(pattern)]
    if inp.get("path"):
        parts.append(f"in {_shorten_path(inp['path'])}")
    if inp.get("glob"):
        parts.append(f"({inp['glob']})")
    return " ".join(parts)


def _task(inp: dict[str, Any]) -> str | None:
    description = inp.get("description") or collapse(inp.get("prompt", ""))
    if not description:
        return None
    agent = inp.get("subagent_type")
    return f"[{agent}] {truncate(description, 70)}" if agent else truncate(description, 70)


def _web_fetch(inp: dict[str, Any]) -> str | None:
    return inp.get("url") or None


def _web_search(inp: dict[str, Any]) -> str | None:
    return inp.get("query") or None


def _todo_write(inp: dict[str, Any]) -> str | None:
    todos = inp.get("todos")
    if not isinstance(todos, list):
        return None
    done = sum(1 for todo in todos if isinstance(todo, dict) and todo.get("status") == "completed")
    return f"{len(todos)} items ({done} done)"


_SUMMARIZERS: dict[str, Summarizer] = {
    "Bash": _bash,
    "BashOutput": lambda inp: inp.get("bash_id") or inp.get("shell_id"),
    "Read": _read,
    "Write": _write,
    "Edit": _edit,
    "NotebookEdit": _edit,
    "Glob": _glob,
    "Grep": _grep,
    "Task": _task,
    "Agent": _task,
    "WebFetch": _web_fetch,
    "web_fetch": _web_fetch,
    "WebSearch": _web_search,
    "web_search": _web_search,
    "TodoWrite": _todo_write,
    "Skill": lambda inp: inp.get("skill"),
    "ToolSearch": lambda inp: inp.get("query"),
    "SendMessage": lambda inp: collapse(inp.get("message", ""))[:70] or None,
}


def register_tool_summarizer(tool_name: str, summarizer: Summarizer) -> None:
    """Teach the formatter how to summarize a custom (e.g. MCP) tool's input."""
    _SUMMARIZERS[tool_name] = summarizer


def _generic(inp: dict[str, Any], limit: int) -> str:
    """Fallback: compact ``key=value`` pairs, skipping bulky values."""
    parts: list[str] = []
    for key, value in inp.items():
        if isinstance(value, (dict, list)):
            rendered = f"<{type(value).__name__} of {len(value)}>"
        elif isinstance(value, str):
            rendered = truncate(collapse(value), 40)
        else:
            rendered = str(value)
        parts.append(f"{key}={rendered}")
        if sum(len(part) for part in parts) > limit:
            break
    return truncate(" ".join(parts), limit)


def summarize_tool_input(name: str, inp: dict[str, Any], limit: int = 100) -> str:
    """One-line summary of a tool call's arguments.

    Falls back to a generic ``key=value`` rendering for tools without a
    registered summarizer, so unknown and MCP tools still read cleanly.
    """
    if not isinstance(inp, dict) or not inp:
        return ""
    summarizer = _SUMMARIZERS.get(name)
    if summarizer is not None:
        try:
            summary = summarizer(inp)
        except Exception:  # a malformed payload must not break rendering
            summary = None
        if summary:
            return truncate(collapse(summary), limit)
    # MCP tools arrive as mcp__<server>__<tool>; try the bare tool name too.
    if name.startswith("mcp__"):
        bare = name.rsplit("__", 1)[-1]
        summarizer = _SUMMARIZERS.get(bare)
        if summarizer is not None:
            summary = summarizer(inp)
            if summary:
                return truncate(collapse(summary), limit)
    return _generic(inp, limit)


def summarize_tool_result(content: Any) -> str:
    """Normalize a tool result's content to plain text.

    Result content is a string for most tools but a list of content blocks
    for others (and for MCP tools); both collapse to text here.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or content)
    if isinstance(content, list):
        chunks: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if "text" in block:
                    chunks.append(str(block["text"]))
                elif block.get("type") == "image":
                    chunks.append("<image>")
                else:
                    chunks.append(str(block))
            else:
                chunks.append(str(block))
        return "\n".join(chunks)
    return str(content)
