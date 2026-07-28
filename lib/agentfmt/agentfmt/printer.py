"""The high-level API most callers use.

:class:`PrettyPrinter` wires a :class:`~agentfmt.parser.MessageParser` to a
renderer, adds spacing between blocks, and accumulates run statistics.
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import AsyncIterable, Iterable
from dataclasses import dataclass, field
from typing import Any, TextIO

from .events import AssistantText, Event, Result, SessionStart, ToolCall, ToolOutput
from .parser import MessageParser
from .render import JsonRenderer, MarkdownRenderer, Renderer, TextRenderer, Verbosity
from .summarize import format_cost, format_duration, format_tokens

__all__ = [
    "PrettyPrinter",
    "Stats",
    "pretty_print",
    "format_message",
    "format_messages",
    "print_stream",
    "collect",
]

# Kinds that read better with a blank line above them.
_SPACED_KINDS = {"session_start", "assistant_text", "result"}

_RENDERERS = {
    "text": TextRenderer,
    "markdown": MarkdownRenderer,
    "json": JsonRenderer,
}


@dataclass
class Stats:
    """Running totals for a session, accumulated as messages are handled."""

    messages: int = 0
    events: int = 0
    tool_calls: Counter[str] = field(default_factory=Counter)
    tool_errors: int = 0
    num_turns: int = 0
    duration_ms: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    is_error: bool = False
    errors: list[str] = field(default_factory=list)
    final_text: str = ""
    assistant_text: list[str] = field(default_factory=list)
    session_id: str | None = None
    model: str | None = None

    @property
    def total_tool_calls(self) -> int:
        return sum(self.tool_calls.values())

    def observe(self, event: Event) -> None:
        """Fold one event into the totals."""
        self.events += 1
        if event.session_id and not self.session_id:
            self.session_id = event.session_id

        if isinstance(event, SessionStart):
            self.model = event.model
        elif isinstance(event, ToolCall):
            self.tool_calls[event.name] += 1
        elif isinstance(event, ToolOutput):
            if event.is_error:
                self.tool_errors += 1
        elif isinstance(event, AssistantText):
            self.assistant_text.append(event.text)
        elif isinstance(event, Result):
            self.num_turns = event.num_turns
            self.duration_ms = event.duration_ms
            self.cost_usd += event.total_cost_usd or 0.0
            usage = event.usage or {}
            self.input_tokens += int(usage.get("input_tokens") or 0)
            self.output_tokens += int(usage.get("output_tokens") or 0)
            self.cache_read_tokens += int(usage.get("cache_read_input_tokens") or 0)
            self.is_error = self.is_error or event.is_error
            self.errors.extend(event.errors)
            self.final_text = event.text or self.final_text

    def summary(self) -> str:
        """A one-line recap of the run."""
        bits = [
            "failed" if self.is_error else "ok",
            format_duration(self.duration_ms),
            f"{self.num_turns} turns",
            f"{self.total_tool_calls} tool calls",
            format_cost(self.cost_usd),
            f"{format_tokens(self.input_tokens)} in / {format_tokens(self.output_tokens)} out",
        ]
        if self.tool_errors:
            bits.append(f"{self.tool_errors} tool errors")
        return " · ".join(bits)


class PrettyPrinter:
    """Parses SDK messages and writes readable output.

    Keep one instance for the length of a run — the underlying parser needs
    continuity to match tool results back to their calls.

    Args:
        verbosity: How much to show; see :class:`~agentfmt.render.Verbosity`.
        renderer: A renderer instance, or ``"text"`` / ``"markdown"`` /
            ``"json"`` to construct one.
        color: Force ANSI color on/off (text renderer only). ``None``
            auto-detects.
        file: Where ``print``/``print_stream`` write. Defaults to stdout.
        **renderer_kwargs: Forwarded to the renderer when built by name.
    """

    def __init__(
        self,
        *,
        verbosity: Verbosity | int = Verbosity.NORMAL,
        renderer: Renderer | str = "text",
        color: bool | None = None,
        file: TextIO | None = None,
        **renderer_kwargs: Any,
    ) -> None:
        self.verbosity = Verbosity(verbosity)
        self.file = file if file is not None else sys.stdout
        self.parser = MessageParser()
        self.stats = Stats()
        self._wrote_anything = False

        if isinstance(renderer, str):
            try:
                factory = _RENDERERS[renderer]
            except KeyError:
                raise ValueError(
                    f"unknown renderer {renderer!r}; expected one of {sorted(_RENDERERS)}"
                ) from None
            if factory is TextRenderer:
                renderer_kwargs.setdefault("color", color)
            self.renderer: Renderer = factory(verbosity=self.verbosity, **renderer_kwargs)
        else:
            self.renderer = renderer

    # -- core ---------------------------------------------------------------

    def handle(self, message: Any) -> list[str]:
        """Parse a message and return the rendered blocks, without printing."""
        self.stats.messages += 1
        blocks: list[str] = []
        for event in self.parser.parse(message):
            self.stats.observe(event)
            rendered = self.renderer.render(event)
            if not rendered:
                continue
            if event.kind in _SPACED_KINDS and (self._wrote_anything or blocks):
                rendered = "\n" + rendered
            blocks.append(rendered)
        if blocks:
            self._wrote_anything = True
        return blocks

    def format(self, message: Any) -> str:
        """Parse a message and return its rendering as one string."""
        return "\n".join(self.handle(message))

    def print(self, message: Any) -> None:
        """Parse a message and write it out."""
        for block in self.handle(message):
            print(block, file=self.file, flush=True)

    def print_all(self, messages: Iterable[Any]) -> Stats:
        """Print every message from a synchronous iterable."""
        for message in messages:
            self.print(message)
        return self.stats

    async def print_stream(self, messages: AsyncIterable[Any]) -> Stats:
        """Print every message from an async iterator (e.g. ``query(...)``)."""
        async for message in messages:
            self.print(message)
        return self.stats


# -- module-level conveniences ---------------------------------------------

_default_printer: PrettyPrinter | None = None


def _shared_printer(**kwargs: Any) -> PrettyPrinter:
    """A process-wide printer, so a bare ``pretty_print(msg)`` still
    correlates tool results with the calls that produced them."""
    global _default_printer
    if _default_printer is None or kwargs:
        _default_printer = PrettyPrinter(**kwargs)
    return _default_printer


def pretty_print(message: Any, **kwargs: Any) -> None:
    """Print one message readably — a drop-in for ``print(message)``.

    Uses a shared printer so tool results are still labeled with their tool
    name. For explicit control (or concurrent sessions), construct a
    :class:`PrettyPrinter` instead.
    """
    _shared_printer(**kwargs).print(message)


def format_message(message: Any, **kwargs: Any) -> str:
    """Render one message to a string instead of printing it."""
    return PrettyPrinter(**kwargs).format(message)


def format_messages(messages: Iterable[Any], **kwargs: Any) -> str:
    """Render a whole list of messages to one string."""
    printer = PrettyPrinter(**kwargs)
    blocks = [block for message in messages for block in printer.handle(message)]
    return "\n".join(blocks)


async def print_stream(messages: AsyncIterable[Any], **kwargs: Any) -> Stats:
    """Consume an async message stream, printing it readably.

    Returns the :class:`Stats` for the run.
    """
    return await PrettyPrinter(**kwargs).print_stream(messages)


async def collect(messages: AsyncIterable[Any], **kwargs: Any) -> tuple[list[Event], Stats]:
    """Drain a stream into parsed events plus stats, printing nothing.

    Useful when you want to inspect a run programmatically rather than
    display it.
    """
    printer = PrettyPrinter(**kwargs)
    events: list[Event] = []
    async for message in messages:
        printer.stats.messages += 1
        for event in printer.parser.parse(message):
            printer.stats.observe(event)
            events.append(event)
    return events, printer.stats
