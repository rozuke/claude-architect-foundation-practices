"""agentfmt — make Claude Agent SDK message streams readable.

The SDK yields dataclasses whose ``repr`` is exhaustive and unreadable.
This package parses that stream into normalized events and renders them as
text, Markdown, or JSON.

Quick start — swap ``print`` for ``pretty_print``::

    from claude_agent_sdk import query
    from agentfmt import pretty_print

    async for message in query(prompt="..."):
        pretty_print(message)

Or hand the whole stream over and get run statistics back::

    from agentfmt import print_stream, Verbosity

    stats = await print_stream(query(prompt="..."), verbosity=Verbosity.VERBOSE)
    print(stats.summary())
"""

from __future__ import annotations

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
from .parser import MessageParser, iter_events, parse_message
from .printer import (
    PrettyPrinter,
    Stats,
    collect,
    format_message,
    format_messages,
    pretty_print,
    print_stream,
)
from .render import (
    JsonRenderer,
    MarkdownRenderer,
    Renderer,
    TextRenderer,
    Theme,
    Verbosity,
    supports_color,
)
from .summarize import register_tool_summarizer, summarize_tool_input, summarize_tool_result

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # high-level
    "pretty_print",
    "print_stream",
    "format_message",
    "format_messages",
    "collect",
    "PrettyPrinter",
    "Stats",
    "Verbosity",
    # parsing
    "MessageParser",
    "parse_message",
    "iter_events",
    # events
    "Event",
    "SessionStart",
    "Thinking",
    "AssistantText",
    "UserText",
    "ToolCall",
    "ToolOutput",
    "TaskEvent",
    "HookEvent",
    "RateLimit",
    "StreamDelta",
    "Notice",
    "Result",
    # rendering
    "Renderer",
    "TextRenderer",
    "MarkdownRenderer",
    "JsonRenderer",
    "Theme",
    "supports_color",
    # extension points
    "register_tool_summarizer",
    "summarize_tool_input",
    "summarize_tool_result",
]
