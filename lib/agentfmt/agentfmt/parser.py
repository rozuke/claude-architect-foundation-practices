"""Turning SDK messages into normalized events.

The parser is deliberately duck-typed: it reads attributes off whatever it
is handed rather than importing ``claude_agent_sdk``. That keeps this
package dependency-free, lets it survive SDK version drift, and means it
can parse the raw CLI JSON dicts (``--output-format stream-json``) with the
same code path as the SDK's dataclasses.

The parser is stateful on purpose — it remembers which tool each
``tool_use_id`` belonged to so tool results can be labeled with a tool name,
which the result block itself does not carry.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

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
from .summarize import collapse, summarize_tool_input, summarize_tool_result

__all__ = ["MessageParser", "parse_message", "iter_events"]

# Class names carrying a richer shape than the base SystemMessage.
_TASK_CLASSES = {
    "TaskStartedMessage": "started",
    "TaskProgressMessage": "progress",
    "TaskNotificationMessage": "notification",
    "TaskUpdatedMessage": "updated",
}


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` off a dataclass attribute or a dict key."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _block_type(block: Any) -> str:
    """Classify a content block from either representation."""
    if isinstance(block, dict):
        return str(block.get("type", "unknown"))
    return {
        "TextBlock": "text",
        "ThinkingBlock": "thinking",
        "ToolUseBlock": "tool_use",
        "ToolResultBlock": "tool_result",
        "ServerToolUseBlock": "server_tool_use",
        "ServerToolResultBlock": "server_tool_result",
    }.get(type(block).__name__, "unknown")


def _message_type(message: Any) -> str:
    """Classify a message from either representation."""
    if isinstance(message, dict):
        return str(message.get("type", "unknown"))
    name = type(message).__name__
    if name in _TASK_CLASSES:
        return "task"
    return {
        "SystemMessage": "system",
        "HookEventMessage": "hook",
        "MirrorErrorMessage": "mirror_error",
        "AssistantMessage": "assistant",
        "UserMessage": "user",
        "ResultMessage": "result",
        "StreamEvent": "stream_event",
        "RateLimitEvent": "rate_limit",
    }.get(name, "unknown")


class MessageParser:
    """Converts SDK messages into :class:`~agentfmt.events.Event` objects.

    Reuse one parser across a whole run: it correlates tool results back to
    the calls that produced them, so a fresh parser per message would render
    every result as an unnamed tool.

    Args:
        summary_width: Character budget for one-line tool-argument summaries.
    """

    def __init__(self, *, summary_width: int = 100) -> None:
        self.summary_width = summary_width
        self._tool_names: dict[str, str] = {}

    def tool_name_for(self, tool_use_id: str) -> str | None:
        """Name of the tool a given ``tool_use_id`` invoked, if seen."""
        return self._tool_names.get(tool_use_id)

    def parse(self, message: Any) -> list[Event]:
        """Parse one SDK message into zero or more events.

        One message can yield several events — an assistant message holding
        a thinking block, prose, and two tool calls becomes four events.
        """
        handler = {
            "system": self._parse_system,
            "task": self._parse_task,
            "hook": self._parse_hook,
            "mirror_error": self._parse_mirror_error,
            "assistant": self._parse_assistant,
            "user": self._parse_user,
            "result": self._parse_result,
            "stream_event": self._parse_stream_event,
            "rate_limit": self._parse_rate_limit,
        }.get(_message_type(message))
        if handler is None:
            return [
                Notice(
                    subtype="unknown",
                    detail=collapse(repr(message))[: self.summary_width],
                    raw=message,
                    severity="debug",
                )
            ]
        return handler(message)

    # -- system ------------------------------------------------------------

    def _parse_system(self, message: Any) -> list[Event]:
        data = _get(message, "data") or (message if isinstance(message, dict) else {})
        subtype = _get(message, "subtype") or data.get("subtype", "")
        common = {
            "session_id": data.get("session_id"),
            "uuid": data.get("uuid"),
            "raw": message,
        }

        if subtype == "init":
            return [
                SessionStart(
                    model=data.get("model", ""),
                    cwd=data.get("cwd", ""),
                    permission_mode=data.get("permissionMode", ""),
                    tools=list(data.get("tools") or []),
                    slash_commands=list(data.get("slash_commands") or []),
                    agents=list(data.get("agents") or []),
                    mcp_servers=list(data.get("mcp_servers") or []),
                    output_style=data.get("output_style"),
                    cli_version=data.get("claude_code_version"),
                    api_key_source=data.get("apiKeySource"),
                    **common,
                )
            ]

        # Hook events arrive as plain system messages when the SDK version
        # predates HookEventMessage.
        if subtype in ("hook_started", "hook_response"):
            return self._parse_hook(message)

        if subtype in ("task_started", "task_progress", "task_notification", "task_updated"):
            return self._parse_task(message)

        detail = ""
        severity = "info"
        if subtype == "thinking_tokens":
            detail = f"{data.get('estimated_tokens', 0)} tokens"
            severity = "debug"
        elif subtype in ("compact_boundary", "compacted"):
            detail = str(data.get("compact_metadata", {}).get("trigger", "")) or "context compacted"
        elif "message" in data:
            detail = collapse(str(data["message"]))
        elif "error" in data:
            detail = collapse(str(data["error"]))
            severity = "error"

        return [Notice(subtype=subtype, detail=detail, data=data, severity=severity, **common)]

    def _parse_task(self, message: Any) -> list[Event]:
        data = _get(message, "data") or {}
        class_phase = _TASK_CLASSES.get(type(message).__name__)
        subtype = _get(message, "subtype") or data.get("subtype", "")
        phase = class_phase or subtype.removeprefix("task_")

        status = _get(message, "status") or data.get("status")
        patch = _get(message, "patch") or data.get("patch") or {}
        if not status and isinstance(patch, dict):
            status = patch.get("status")

        severity: Any = "info"
        if status in ("failed", "killed"):
            severity = "error"
        elif status == "stopped":
            severity = "warning"

        return [
            TaskEvent(
                task_id=_get(message, "task_id") or data.get("task_id", ""),
                phase=phase,
                description=_get(message, "description") or data.get("description", ""),
                status=status,
                summary=_get(message, "summary") or data.get("summary", ""),
                usage=_get(message, "usage") or data.get("usage"),
                last_tool_name=_get(message, "last_tool_name") or data.get("last_tool_name"),
                session_id=_get(message, "session_id") or data.get("session_id"),
                uuid=_get(message, "uuid") or data.get("uuid"),
                parent_tool_use_id=_get(message, "tool_use_id") or data.get("tool_use_id"),
                severity=severity,
                raw=message,
            )
        ]

    def _parse_hook(self, message: Any) -> list[Event]:
        data = _get(message, "data") or {}
        subtype = _get(message, "subtype") or data.get("subtype", "")
        exit_code = data.get("exit_code")
        return [
            HookEvent(
                hook_event_name=_get(message, "hook_event_name") or data.get("hook_event", ""),
                phase=subtype,
                exit_code=exit_code,
                outcome=data.get("outcome"),
                output=collapse(str(data.get("output", ""))),
                session_id=_get(message, "session_id") or data.get("session_id"),
                uuid=_get(message, "uuid") or data.get("uuid"),
                severity="error" if exit_code not in (None, 0) else "debug",
                raw=message,
            )
        ]

    def _parse_mirror_error(self, message: Any) -> list[Event]:
        data = _get(message, "data") or {}
        return [
            Notice(
                subtype="mirror_error",
                detail=collapse(str(_get(message, "error") or data.get("error", ""))),
                data=data,
                severity="warning",
                raw=message,
            )
        ]

    # -- assistant / user --------------------------------------------------

    def _parse_assistant(self, message: Any) -> list[Event]:
        if isinstance(message, dict):
            inner = message.get("message") or {}
            content = inner.get("content") or []
            model = inner.get("model")
            session_id = message.get("session_id")
            uuid = message.get("uuid")
            parent = message.get("parent_tool_use_id")
            error = message.get("error")
        else:
            content = _get(message, "content") or []
            model = _get(message, "model")
            session_id = _get(message, "session_id")
            uuid = _get(message, "uuid")
            parent = _get(message, "parent_tool_use_id")
            error = _get(message, "error")

        common = {
            "session_id": session_id,
            "uuid": uuid,
            "parent_tool_use_id": parent,
            "raw": message,
        }
        events: list[Event] = []

        if error:
            events.append(
                Notice(subtype="assistant_error", detail=str(error), severity="error", **common)
            )

        for block in content:
            events.extend(self._parse_block(block, common, model=model))
        return events

    def _parse_block(self, block: Any, common: dict[str, Any], *, model: str | None) -> list[Event]:
        block_type = _block_type(block)

        if block_type == "text":
            text = _get(block, "text", "") or ""
            return [AssistantText(text=text, model=model, **common)] if text.strip() else []

        if block_type == "thinking":
            return [Thinking(text=_get(block, "thinking", "") or "", severity="debug", **common)]

        if block_type in ("tool_use", "server_tool_use"):
            tool_id = _get(block, "id", "") or ""
            name = _get(block, "name", "") or ""
            tool_input = _get(block, "input") or {}
            self._tool_names[tool_id] = name
            return [
                ToolCall(
                    tool_id=tool_id,
                    name=name,
                    input=tool_input,
                    summary=summarize_tool_input(name, tool_input, self.summary_width),
                    server_side=block_type == "server_tool_use",
                    **common,
                )
            ]

        if block_type in ("tool_result", "server_tool_result"):
            return [self._parse_tool_result(block, common, server=block_type.startswith("server"))]

        return [
            Notice(
                subtype=f"block:{block_type}",
                detail=collapse(repr(block))[: self.summary_width],
                severity="debug",
                **common,
            )
        ]

    def _parse_tool_result(self, block: Any, common: dict[str, Any], *, server: bool) -> Event:
        tool_id = _get(block, "tool_use_id", "") or ""
        content = summarize_tool_result(_get(block, "content"))
        is_error = bool(_get(block, "is_error"))
        return ToolOutput(
            tool_id=tool_id,
            name=self._tool_names.get(tool_id),
            content=content,
            is_error=is_error,
            server_side=server,
            severity="error" if is_error else "info",
            **common,
        )

    def _parse_user(self, message: Any) -> list[Event]:
        if isinstance(message, dict):
            inner = message.get("message") or {}
            content = inner.get("content", message.get("content"))
            session_id = message.get("session_id")
            uuid = message.get("uuid")
            parent = message.get("parent_tool_use_id")
            structured = message.get("tool_use_result")
        else:
            content = _get(message, "content")
            session_id = _get(message, "session_id")
            uuid = _get(message, "uuid")
            parent = _get(message, "parent_tool_use_id")
            structured = _get(message, "tool_use_result")

        common = {
            "session_id": session_id,
            "uuid": uuid,
            "parent_tool_use_id": parent,
            "raw": message,
        }

        if isinstance(content, str):
            return [UserText(text=content, **common)] if content.strip() else []

        events: list[Event] = []
        for block in content or []:
            block_type = _block_type(block)
            if block_type in ("tool_result", "server_tool_result"):
                event = self._parse_tool_result(
                    block, common, server=block_type.startswith("server")
                )
                # The SDK hangs the tool's structured payload off the message,
                # not the block, so attach it here.
                if isinstance(event, ToolOutput):
                    event.structured = structured
                events.append(event)
            elif block_type == "text":
                text = _get(block, "text", "") or ""
                if text.strip():
                    events.append(UserText(text=text, **common))
            else:
                events.extend(self._parse_block(block, common, model=None))
        return events

    # -- terminal / transport ---------------------------------------------

    def _parse_result(self, message: Any) -> list[Event]:
        is_error = bool(_get(message, "is_error"))
        return [
            Result(
                subtype=_get(message, "subtype", "") or "",
                is_error=is_error,
                text=_get(message, "result") or "",
                num_turns=_get(message, "num_turns", 0) or 0,
                duration_ms=_get(message, "duration_ms", 0) or 0,
                duration_api_ms=_get(message, "duration_api_ms", 0) or 0,
                total_cost_usd=_get(message, "total_cost_usd"),
                usage=_get(message, "usage") or {},
                model_usage=_get(message, "model_usage") or {},
                errors=list(_get(message, "errors") or []),
                permission_denials=list(_get(message, "permission_denials") or []),
                terminal_reason=_get(message, "terminal_reason"),
                api_error_status=_get(message, "api_error_status"),
                session_id=_get(message, "session_id"),
                uuid=_get(message, "uuid"),
                severity="error" if is_error else "info",
                raw=message,
            )
        ]

    def _parse_stream_event(self, message: Any) -> list[Event]:
        event = _get(message, "event") or {}
        event_type = str(event.get("type", "")) if isinstance(event, dict) else ""
        text = ""
        if isinstance(event, dict):
            delta = event.get("delta") or {}
            if isinstance(delta, dict):
                text = str(delta.get("text") or delta.get("thinking") or "")
        return [
            StreamDelta(
                event_type=event_type,
                text=text,
                session_id=_get(message, "session_id"),
                uuid=_get(message, "uuid"),
                parent_tool_use_id=_get(message, "parent_tool_use_id"),
                severity="debug",
                raw=message,
            )
        ]

    def _parse_rate_limit(self, message: Any) -> list[Event]:
        info = _get(message, "rate_limit_info") or {}
        status = _get(info, "status", "") or ""
        return [
            RateLimit(
                status=status,
                limit_type=_get(info, "rate_limit_type"),
                resets_at=_get(info, "resets_at"),
                utilization=_get(info, "utilization"),
                overage_status=_get(info, "overage_status"),
                overage_disabled_reason=_get(info, "overage_disabled_reason"),
                session_id=_get(message, "session_id"),
                uuid=_get(message, "uuid"),
                severity={"rejected": "error", "allowed_warning": "warning"}.get(status, "debug"),
                raw=message,
            )
        ]


def parse_message(message: Any, parser: MessageParser | None = None) -> list[Event]:
    """Parse a single message. Pass a ``parser`` to keep tool-name context."""
    return (parser or MessageParser()).parse(message)


def iter_events(messages: Iterable[Any], parser: MessageParser | None = None) -> Iterator[Event]:
    """Parse an iterable of messages into a flat stream of events."""
    parser = parser or MessageParser()
    for message in messages:
        yield from parser.parse(message)
