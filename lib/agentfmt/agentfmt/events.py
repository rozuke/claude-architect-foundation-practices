"""Normalized event model.

The SDK's message stream is a union of dataclasses whose shapes vary by
message type, plus a lot of transport-level noise. Parsing collapses that
into a flat sequence of :class:`Event` objects with a stable ``kind``
discriminator, so renderers (and any other consumer) branch on one field
instead of on the SDK's type union.

Events carry the original object in ``raw`` — nothing is lost by going
through this layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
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
    "EventKind",
    "Severity",
]

EventKind = Literal[
    "session_start",
    "thinking",
    "assistant_text",
    "user_text",
    "tool_call",
    "tool_output",
    "task",
    "hook",
    "rate_limit",
    "stream_delta",
    "notice",
    "result",
]

Severity = Literal["debug", "info", "warning", "error"]


@dataclass
class Event:
    """Base class for every normalized event.

    Attributes:
        kind: Discriminator; each subclass fixes this to a constant.
        session_id: Session the event belongs to, when the SDK reported one.
        uuid: The SDK's unique id for the underlying message, if any.
        parent_tool_use_id: Set when the event came from inside a subagent —
            the id of the ``Task`` tool call that spawned it.
        severity: Rough importance, used by renderers to pick a color.
        raw: The original SDK message (or dict) this event was parsed from.
    """

    kind: EventKind = field(init=False, default="notice")
    session_id: str | None = None
    uuid: str | None = None
    parent_tool_use_id: str | None = None
    severity: Severity = "info"
    raw: Any = None

    @property
    def is_nested(self) -> bool:
        """True when the event was produced inside a subagent."""
        return self.parent_tool_use_id is not None


@dataclass
class SessionStart(Event):
    """The ``system``/``init`` handshake that opens every run."""

    kind: EventKind = field(init=False, default="session_start")
    model: str = ""
    cwd: str = ""
    permission_mode: str = ""
    tools: list[str] = field(default_factory=list)
    slash_commands: list[str] = field(default_factory=list)
    agents: list[str] = field(default_factory=list)
    mcp_servers: list[Any] = field(default_factory=list)
    output_style: str | None = None
    cli_version: str | None = None
    api_key_source: str | None = None


@dataclass
class Thinking(Event):
    """An extended-thinking block.

    ``text`` is empty for encrypted/redacted thinking, which is the common
    case over the SDK transport — ``redacted`` says which it was.
    """

    kind: EventKind = field(init=False, default="thinking")
    text: str = ""

    @property
    def redacted(self) -> bool:
        return not self.text.strip()


@dataclass
class AssistantText(Event):
    """Prose the assistant emitted."""

    kind: EventKind = field(init=False, default="assistant_text")
    text: str = ""
    model: str | None = None


@dataclass
class UserText(Event):
    """Text sent by the user (or replayed by the CLI)."""

    kind: EventKind = field(init=False, default="user_text")
    text: str = ""


@dataclass
class ToolCall(Event):
    """A tool invocation.

    ``summary`` is a one-line, human-facing rendering of the arguments —
    ``rustc main.rs`` rather than the full input dict. ``server_side`` marks
    tools the API runs itself (web_search, code_execution, ...), which never
    need a result from the caller.
    """

    kind: EventKind = field(init=False, default="tool_call")
    tool_id: str = ""
    name: str = ""
    input: dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    server_side: bool = False


@dataclass
class ToolOutput(Event):
    """The result of a tool invocation.

    ``name`` is filled in by the parser from the matching :class:`ToolCall`,
    since the SDK's result block only carries the tool-use id.
    """

    kind: EventKind = field(init=False, default="tool_output")
    tool_id: str = ""
    name: str | None = None
    content: str = ""
    is_error: bool = False
    structured: Any = None
    server_side: bool = False


@dataclass
class TaskEvent(Event):
    """Lifecycle event for a background task / subagent."""

    kind: EventKind = field(init=False, default="task")
    task_id: str = ""
    phase: str = ""  # started | progress | notification | updated
    description: str = ""
    status: str | None = None
    summary: str = ""
    usage: dict[str, Any] | None = None
    last_tool_name: str | None = None


@dataclass
class HookEvent(Event):
    """A hook lifecycle event (only emitted with ``include_hook_events``)."""

    kind: EventKind = field(init=False, default="hook")
    hook_event_name: str = ""
    phase: str = ""  # hook_started | hook_response
    exit_code: int | None = None
    outcome: str | None = None
    output: str = ""


@dataclass
class RateLimit(Event):
    """A rate-limit status transition reported by the CLI."""

    kind: EventKind = field(init=False, default="rate_limit")
    status: str = ""
    limit_type: str | None = None
    resets_at: int | None = None
    utilization: float | None = None
    overage_status: str | None = None
    overage_disabled_reason: str | None = None


@dataclass
class StreamDelta(Event):
    """A partial-message update from ``include_partial_messages``."""

    kind: EventKind = field(init=False, default="stream_delta")
    event_type: str = ""
    text: str = ""


@dataclass
class Notice(Event):
    """Any system message without a richer event of its own.

    Covers ``thinking_tokens`` progress pings, compaction notices, and
    anything the CLI adds after this library was written — unknown subtypes
    degrade to a Notice rather than being dropped.
    """

    kind: EventKind = field(init=False, default="notice")
    subtype: str = ""
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class Result(Event):
    """The terminal message of a run: outcome, cost, and usage."""

    kind: EventKind = field(init=False, default="result")
    subtype: str = ""
    is_error: bool = False
    text: str = ""
    num_turns: int = 0
    duration_ms: int = 0
    duration_api_ms: int = 0
    total_cost_usd: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    model_usage: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    permission_denials: list[Any] = field(default_factory=list)
    terminal_reason: str | None = None
    api_error_status: int | None = None
