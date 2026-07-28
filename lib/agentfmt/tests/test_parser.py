from __future__ import annotations

import pytest
from conftest import (
    AssistantMessage,
    RateLimitEvent,
    RateLimitInfo,
    ResultMessage,
    ServerToolUseBlock,
    StreamEvent,
    SystemMessage,
    TaskStartedMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from agentfmt import (
    AssistantText,
    MessageParser,
    Notice,
    RateLimit,
    Result,
    SessionStart,
    StreamDelta,
    TaskEvent,
    Thinking,
    ToolCall,
    ToolOutput,
    iter_events,
)


def kinds(events) -> list[str]:
    return [event.kind for event in events]


def test_init_message_becomes_session_start(init_message):
    (event,) = MessageParser().parse(init_message)
    assert isinstance(event, SessionStart)
    assert event.model == "claude-sonnet-5"
    assert event.tools == ["Read", "Edit", "Bash"]
    assert event.permission_mode == "default"
    assert event.cli_version == "2.1.220"
    assert event.session_id.startswith("bf9838c8")


def test_tool_result_is_labeled_with_its_tool_name():
    parser = MessageParser()
    parser.parse(AssistantMessage(content=[ToolUseBlock(id="t1", name="Bash", input={"command": "ls"})]))
    (output,) = parser.parse(UserMessage(content=[ToolResultBlock(tool_use_id="t1", content="a\nb")]))
    assert isinstance(output, ToolOutput)
    assert output.name == "Bash"
    assert output.content == "a\nb"
    assert output.is_error is False


def test_unmatched_tool_result_has_no_name():
    (output,) = MessageParser().parse(
        UserMessage(content=[ToolResultBlock(tool_use_id="unknown", content="x")])
    )
    assert output.name is None


def test_tool_call_summary_is_the_command():
    (event,) = MessageParser().parse(
        AssistantMessage(
            content=[ToolUseBlock(id="t1", name="Bash", input={"command": "rustc  main.rs"})]
        )
    )
    assert isinstance(event, ToolCall)
    assert event.summary == "rustc main.rs"


def test_one_message_can_yield_several_events():
    events = MessageParser().parse(
        AssistantMessage(
            content=[
                ThinkingBlock(thinking="hmm"),
                TextBlock(text="Let me look."),
                ToolUseBlock(id="t1", name="Read", input={"file_path": "/a/b/c.py"}),
            ]
        )
    )
    assert kinds(events) == ["thinking", "assistant_text", "tool_call"]


def test_empty_text_blocks_are_dropped():
    assert MessageParser().parse(AssistantMessage(content=[TextBlock(text="   ")])) == []


def test_empty_thinking_is_marked_redacted():
    (event,) = MessageParser().parse(AssistantMessage(content=[ThinkingBlock(thinking="")]))
    assert isinstance(event, Thinking)
    assert event.redacted is True


def test_error_result_carries_error_severity():
    parser = MessageParser()
    parser.parse(AssistantMessage(content=[ToolUseBlock(id="t1", name="Read", input={})]))
    (output,) = parser.parse(
        UserMessage(content=[ToolResultBlock(tool_use_id="t1", content="nope", is_error=True)])
    )
    assert output.is_error is True
    assert output.severity == "error"


def test_list_content_tool_results_flatten_to_text():
    (output,) = MessageParser().parse(
        UserMessage(
            content=[
                ToolResultBlock(
                    tool_use_id="t1",
                    content=[{"type": "text", "text": "line one"}, {"type": "image"}],
                )
            ]
        )
    )
    assert output.content == "line one\n<image>"


def test_server_tool_use_is_flagged():
    (event,) = MessageParser().parse(
        AssistantMessage(
            content=[ServerToolUseBlock(id="s1", name="web_search", input={"query": "rust macros"})]
        )
    )
    assert event.server_side is True
    assert event.summary == "rust macros"


def test_result_message_totals():
    (event,) = MessageParser().parse(
        ResultMessage(
            duration_ms=15092,
            num_turns=6,
            total_cost_usd=0.1392,
            usage={"input_tokens": 12, "output_tokens": 881},
            result="done",
        )
    )
    assert isinstance(event, Result)
    assert event.num_turns == 6
    assert event.text == "done"
    assert event.is_error is False


def test_rate_limit_severity_tracks_status():
    def severity(status: str) -> str:
        (event,) = MessageParser().parse(
            RateLimitEvent(rate_limit_info=RateLimitInfo(status=status))
        )
        assert isinstance(event, RateLimit)
        return event.severity

    assert severity("allowed") == "debug"
    assert severity("allowed_warning") == "warning"
    assert severity("rejected") == "error"


def test_thinking_tokens_is_a_debug_notice():
    (event,) = MessageParser().parse(
        SystemMessage(subtype="thinking_tokens", data={"estimated_tokens": 50})
    )
    assert isinstance(event, Notice)
    assert event.severity == "debug"
    assert "50 tokens" in event.detail


def test_task_message_parses_phase_from_class():
    (event,) = MessageParser().parse(
        TaskStartedMessage(
            subtype="task_started",
            data={},
            task_id="task_1",
            description="explore repo",
            uuid="u",
            session_id="s",
        )
    )
    assert isinstance(event, TaskEvent)
    assert event.phase == "started"
    assert event.description == "explore repo"


def test_stream_event_extracts_delta_text():
    (event,) = MessageParser().parse(
        StreamEvent(
            uuid="u",
            session_id="s",
            event={"type": "content_block_delta", "delta": {"text": "hi"}},
        )
    )
    assert isinstance(event, StreamDelta)
    assert event.text == "hi"


def test_unknown_message_degrades_to_notice():
    (event,) = MessageParser().parse(object())
    assert isinstance(event, Notice)
    assert event.subtype == "unknown"


def test_unknown_system_subtype_is_preserved():
    (event,) = MessageParser().parse(SystemMessage(subtype="brand_new_thing", data={"a": 1}))
    assert isinstance(event, Notice)
    assert event.subtype == "brand_new_thing"
    assert event.data == {"a": 1}


def test_subagent_events_are_marked_nested():
    (event,) = MessageParser().parse(
        AssistantMessage(content=[TextBlock(text="inner")], parent_tool_use_id="toolu_parent")
    )
    assert event.is_nested is True


def test_raw_message_is_retained(init_message):
    (event,) = MessageParser().parse(init_message)
    assert event.raw is init_message


def test_iter_events_over_a_transcript(transcript):
    events = list(iter_events(transcript))
    assert kinds(events) == [
        "session_start",
        "rate_limit",
        "thinking",
        "tool_call",
        "tool_output",
        "tool_call",
        "tool_output",
        "notice",
        "tool_call",
        "tool_output",
        "assistant_text",
        "result",
    ]
    assert [e.name for e in events if e.kind == "tool_output"] == ["Bash", "Read", "Edit"]


# -- raw stream-json dicts --------------------------------------------------


def test_parses_wire_format_dicts():
    parser = MessageParser()
    events = parser.parse(
        {
            "type": "assistant",
            "session_id": "s1",
            "message": {
                "model": "claude-opus-5",
                "content": [
                    {"type": "text", "text": "checking"},
                    {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
                ],
            },
        }
    )
    assert kinds(events) == ["assistant_text", "tool_call"]
    assert events[0].model == "claude-opus-5"

    (output,) = parser.parse(
        {
            "type": "user",
            "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "a.py"}]},
        }
    )
    assert output.name == "Bash"


def test_parses_wire_format_init():
    (event,) = MessageParser().parse(
        {"type": "system", "subtype": "init", "model": "claude-opus-5", "tools": ["Bash"]}
    )
    assert isinstance(event, SessionStart)
    assert event.model == "claude-opus-5"


def test_plain_string_user_content():
    (event,) = MessageParser().parse(UserMessage(content="fix the bug"))
    assert isinstance(event, AssistantText) is False
    assert event.kind == "user_text"
    assert event.text == "fix the bug"


@pytest.mark.parametrize("payload", [{}, {"content": None}])
def test_malformed_messages_do_not_raise(payload):
    MessageParser().parse(payload)
