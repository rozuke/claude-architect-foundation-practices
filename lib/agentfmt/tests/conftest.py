"""Stand-in message classes mirroring the SDK's dataclass shapes.

The parser is duck-typed, so tests use local look-alikes instead of
depending on ``claude_agent_sdk``. Class names matter — that is what the
parser dispatches on. ``tests/test_real_sdk.py`` covers the genuine
dataclasses when the SDK happens to be installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest


@dataclass
class TextBlock:
    text: str


@dataclass
class ThinkingBlock:
    thinking: str
    signature: str = ""


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class ToolResultBlock:
    tool_use_id: str
    content: Any = None
    is_error: bool | None = None


@dataclass
class ServerToolUseBlock:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class SystemMessage:
    subtype: str
    data: dict[str, Any]


@dataclass
class AssistantMessage:
    content: list[Any]
    model: str = "claude-sonnet-5"
    parent_tool_use_id: str | None = None
    error: str | None = None
    usage: dict[str, Any] | None = None
    message_id: str | None = None
    stop_reason: str | None = None
    session_id: str | None = None
    uuid: str | None = None


@dataclass
class UserMessage:
    content: Any
    uuid: str | None = None
    parent_tool_use_id: str | None = None
    tool_use_result: dict[str, Any] | None = None


@dataclass
class ResultMessage:
    subtype: str = "success"
    duration_ms: int = 0
    duration_api_ms: int = 0
    is_error: bool = False
    num_turns: int = 0
    session_id: str = "s1"
    stop_reason: str | None = None
    total_cost_usd: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    result: str | None = None
    model_usage: dict[str, Any] = field(default_factory=dict)
    permission_denials: list[Any] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    api_error_status: int | None = None
    uuid: str | None = None
    terminal_reason: str | None = None


@dataclass
class RateLimitInfo:
    status: str
    resets_at: int | None = None
    rate_limit_type: str | None = None
    utilization: float | None = None
    overage_status: str | None = None
    overage_resets_at: int | None = None
    overage_disabled_reason: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class RateLimitEvent:
    rate_limit_info: RateLimitInfo
    uuid: str = "u1"
    session_id: str = "s1"


@dataclass
class StreamEvent:
    uuid: str
    session_id: str
    event: dict[str, Any]
    parent_tool_use_id: str | None = None


@dataclass
class TaskStartedMessage(SystemMessage):
    task_id: str = ""
    description: str = ""
    uuid: str = ""
    session_id: str = ""
    tool_use_id: str | None = None
    task_type: str | None = None


SESSION_ID = "bf9838c8-73de-4c60-8e8a-eac4c471ecea"


@pytest.fixture
def init_message() -> SystemMessage:
    return SystemMessage(
        subtype="init",
        data={
            "type": "system",
            "subtype": "init",
            "cwd": "/home/rozuke/Documents/projects/python/claude-agent-sdk",
            "session_id": SESSION_ID,
            "tools": ["Read", "Edit", "Bash"],
            "mcp_servers": [],
            "model": "claude-sonnet-5",
            "permissionMode": "default",
            "claude_code_version": "2.1.220",
            "uuid": "be8649b2",
        },
    )


@pytest.fixture
def transcript(init_message: SystemMessage) -> list[Any]:
    """A trimmed version of a real bug-fixing run."""
    return [
        init_message,
        RateLimitEvent(
            rate_limit_info=RateLimitInfo(
                status="allowed", resets_at=1785220800, rate_limit_type="five_hour"
            ),
            session_id=SESSION_ID,
        ),
        AssistantMessage(content=[ThinkingBlock(thinking="", signature="abc")]),
        AssistantMessage(
            content=[
                ToolUseBlock(
                    id="toolu_01EY",
                    name="Bash",
                    input={
                        "command": 'find . -name "main.rs" -not -path "*/target/*"',
                        "description": "Locate main.rs",
                    },
                )
            ]
        ),
        UserMessage(content=[ToolResultBlock(tool_use_id="toolu_01EY", content="./main.rs")]),
        AssistantMessage(
            content=[ToolUseBlock(id="toolu_01Pt", name="Read", input={"file_path": "/main.rs"})]
        ),
        UserMessage(
            content=[
                ToolResultBlock(
                    tool_use_id="toolu_01Pt", content="File does not exist.", is_error=True
                )
            ]
        ),
        SystemMessage(
            subtype="thinking_tokens",
            data={"estimated_tokens": 50, "session_id": SESSION_ID},
        ),
        AssistantMessage(
            content=[
                ToolUseBlock(
                    id="toolu_01BB",
                    name="Edit",
                    input={
                        "file_path": "/home/rozuke/main.rs",
                        "old_string": '    printlnna!("Hello, Wor!");',
                        "new_string": '    println!("Hello, World!");',
                        "replace_all": False,
                    },
                )
            ]
        ),
        UserMessage(
            content=[ToolResultBlock(tool_use_id="toolu_01BB", content="updated successfully")]
        ),
        AssistantMessage(content=[TextBlock(text="Found and fixed it.\nIt was a typo.")]),
        ResultMessage(
            subtype="success",
            duration_ms=15092,
            duration_api_ms=16162,
            is_error=False,
            num_turns=6,
            session_id=SESSION_ID,
            total_cost_usd=0.1392095,
            usage={
                "input_tokens": 12,
                "output_tokens": 881,
                "cache_read_input_tokens": 80785,
                "cache_creation_input_tokens": 16853,
            },
            result="Found and fixed it.",
            terminal_reason="completed",
        ),
    ]
