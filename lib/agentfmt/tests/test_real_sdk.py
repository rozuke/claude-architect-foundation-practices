"""Parity check against the genuine SDK dataclasses, when installed."""

from __future__ import annotations

import pytest

sdk = pytest.importorskip("claude_agent_sdk", reason="claude-agent-sdk not installed")

from agentfmt import MessageParser, SessionStart, ToolCall, ToolOutput, Verbosity, format_messages


def test_parses_real_sdk_dataclasses():
    parser = MessageParser()

    (session,) = parser.parse(
        sdk.SystemMessage(
            subtype="init",
            data={"subtype": "init", "model": "claude-sonnet-5", "tools": ["Bash"], "cwd": "/tmp"},
        )
    )
    assert isinstance(session, SessionStart)
    assert session.model == "claude-sonnet-5"

    (call,) = parser.parse(
        sdk.AssistantMessage(
            content=[sdk.ToolUseBlock(id="t1", name="Bash", input={"command": "rustc main.rs"})],
            model="claude-sonnet-5",
        )
    )
    assert isinstance(call, ToolCall)
    assert call.summary == "rustc main.rs"

    (output,) = parser.parse(
        sdk.UserMessage(
            content=[sdk.ToolResultBlock(tool_use_id="t1", content="Hello, World!")]
        )
    )
    assert isinstance(output, ToolOutput)
    assert output.name == "Bash"

    (result,) = parser.parse(
        sdk.ResultMessage(
            subtype="success",
            duration_ms=15092,
            duration_api_ms=16162,
            is_error=False,
            num_turns=6,
            session_id="s1",
            total_cost_usd=0.139,
            usage={"input_tokens": 12, "output_tokens": 881},
            result="Fixed it.",
        )
    )
    assert result.text == "Fixed it."


def test_renders_a_real_sdk_transcript():
    out = format_messages(
        [
            sdk.AssistantMessage(
                content=[sdk.TextBlock(text="Done.")], model="claude-sonnet-5"
            ),
            sdk.ResultMessage(
                subtype="success",
                duration_ms=1000,
                duration_api_ms=900,
                is_error=False,
                num_turns=1,
                session_id="s1",
                total_cost_usd=0.01,
                usage={"input_tokens": 1, "output_tokens": 2},
                result="Done.",
            ),
        ],
        color=False,
        verbosity=Verbosity.NORMAL,
    )
    assert "Done." in out and "1.0s" in out
