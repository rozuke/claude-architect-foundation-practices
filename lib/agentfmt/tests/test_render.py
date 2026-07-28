from __future__ import annotations

import io
import json

import pytest
from conftest import AssistantMessage, TextBlock, ToolResultBlock, ToolUseBlock, UserMessage

from agentfmt import (
    JsonRenderer,
    MarkdownRenderer,
    PrettyPrinter,
    TextRenderer,
    Verbosity,
    format_messages,
    register_tool_summarizer,
)
from agentfmt.summarize import format_cost, format_duration, format_tokens, summarize_tool_input


def render(transcript, **kwargs) -> str:
    kwargs.setdefault("color", False)
    return format_messages(transcript, **kwargs)


# -- text renderer ----------------------------------------------------------


def test_normal_output_is_readable(transcript):
    out = render(transcript, verbosity=Verbosity.NORMAL)
    assert "claude-sonnet-5" in out
    assert "Bash" in out and "find . -name" in out
    assert "Found and fixed it." in out
    assert "Done" in out and "15.1s" in out and "$0.14" in out
    # noise stays out at NORMAL
    assert "thinking_tokens" not in out
    assert "Thinking" not in out


def test_quiet_prints_only_the_answer(transcript):
    out = render(transcript, verbosity=Verbosity.QUIET)
    assert out.strip() == "Found and fixed it."


def test_verbose_adds_thinking_and_rate_limits(transcript):
    out = render(transcript, verbosity=Verbosity.VERBOSE)
    assert "Thinking (redacted)" in out
    assert "rate limit" in out
    assert "five_hour" in out


def test_debug_shows_everything(transcript):
    out = render(transcript, verbosity=Verbosity.DEBUG)
    assert "thinking_tokens" in out


def test_errors_are_surfaced_at_normal_verbosity(transcript):
    out = render(transcript, verbosity=Verbosity.NORMAL)
    assert "File does not exist." in out


def test_color_can_be_forced_on_and_off(transcript):
    assert "\033[" in render(transcript, color=True)
    assert "\033[" not in render(transcript, color=False)


def test_ascii_only_avoids_unicode_glyphs(transcript):
    out = render(transcript, ascii_only=True)
    assert "⚒" not in out and "✔" not in out
    assert out.isascii()


def test_long_tool_output_is_truncated():
    messages = [
        AssistantMessage(content=[ToolUseBlock(id="t1", name="Bash", input={"command": "ls"})]),
        UserMessage(
            content=[ToolResultBlock(tool_use_id="t1", content="\n".join(f"line {i}" for i in range(50)))]
        ),
    ]
    out = render(messages, verbosity=Verbosity.VERBOSE, max_output_lines=5)
    assert "line 4" in out
    assert "line 40" not in out
    assert "more lines" in out


def test_failed_result_is_reported_as_failure():
    from conftest import ResultMessage

    out = render(
        [ResultMessage(is_error=True, subtype="error_max_turns", errors=["hit the cap"])],
        verbosity=Verbosity.NORMAL,
    )
    assert "Failed" in out and "error_max_turns" in out and "hit the cap" in out


def test_nested_subagent_output_is_indented():
    out = render(
        [AssistantMessage(content=[TextBlock(text="inner")], parent_tool_use_id="t_parent")]
    )
    assert "│" in out


def test_printer_returns_stats(transcript):
    printer = PrettyPrinter(file=io.StringIO(), color=False)
    printer.print_all(transcript)
    stats = printer.stats
    assert stats.total_tool_calls == 3
    assert stats.tool_calls["Bash"] == 1
    assert stats.tool_errors == 1
    assert stats.num_turns == 6
    assert stats.model == "claude-sonnet-5"
    assert "ok" in stats.summary() and "15.1s" in stats.summary()


def test_printer_writes_to_the_given_file(transcript):
    buffer = io.StringIO()
    PrettyPrinter(file=buffer, color=False).print_all(transcript)
    assert "Found and fixed it." in buffer.getvalue()


def test_unknown_renderer_name_is_rejected():
    with pytest.raises(ValueError, match="unknown renderer"):
        PrettyPrinter(renderer="yaml")


# -- other renderers --------------------------------------------------------


def test_markdown_renderer(transcript):
    out = format_messages(transcript, renderer="markdown", verbosity=Verbosity.VERBOSE)
    assert "## Session" in out
    assert "**`Bash`**" in out
    assert "<details>" in out
    assert "✅ Done" in out


def test_json_renderer_emits_one_object_per_event(transcript):
    out = format_messages(transcript, renderer="json")
    rows = [json.loads(line) for line in out.splitlines() if line.strip()]
    assert rows[0]["kind"] == "session_start"
    assert rows[-1]["kind"] == "result"
    assert all("raw" not in row for row in rows)


def test_json_renderer_can_include_raw(transcript):
    out = format_messages(transcript[:1], renderer="json", include_raw=True)
    assert "raw" in json.loads(out)


# -- summarizers ------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "payload", "expected"),
    [
        ("Bash", {"command": "cargo build"}, "cargo build"),
        ("Read", {"file_path": "/a/b/c/main.rs"}, ".../c/main.rs"),
        ("Write", {"file_path": "/a/x.py", "content": "1\n2\n3"}, ".../a/x.py (3 lines)"),
        ("Glob", {"pattern": "**/*.rs"}, "**/*.rs"),
        ("WebFetch", {"url": "https://example.com"}, "https://example.com"),
        ("Task", {"description": "audit deps", "subagent_type": "Explore"}, "[Explore] audit deps"),
    ],
)
def test_tool_input_summaries(name, payload, expected):
    assert summarize_tool_input(name, payload) == expected


def test_edit_summary_shows_the_replacement():
    summary = summarize_tool_input(
        "Edit", {"file_path": "/a/main.rs", "old_string": "foo", "new_string": "bar"}
    )
    assert "→" in summary and "foo" in summary and "bar" in summary


def test_unknown_tool_falls_back_to_key_values():
    assert "depth=3" in summarize_tool_input("MysteryTool", {"depth": 3})


def test_mcp_tools_reuse_the_bare_name_summarizer():
    assert summarize_tool_input("mcp__server__WebSearch", {"query": "rust"}) == "rust"


def test_custom_summarizer_can_be_registered():
    register_tool_summarizer("Deploy", lambda inp: f"→ {inp['env']}")
    assert summarize_tool_input("Deploy", {"env": "prod"}) == "→ prod"


def test_summarizer_failure_falls_back_instead_of_raising():
    register_tool_summarizer("Broken", lambda inp: 1 / 0)
    assert summarize_tool_input("Broken", {"a": 1}) == "a=1"


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, "?"), (500, "500ms"), (15092, "15.1s"), (95000, "1m35s"), (7_200_000, "2h00m")],
)
def test_format_duration(value, expected):
    assert format_duration(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"), [(None, "n/a"), (0, "$0"), (0.0001392, "$0.0001"), (1.239, "$1.24")]
)
def test_format_cost(value, expected):
    assert format_cost(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"), [(None, "0"), (881, "881"), (16853, "16.9k"), (2_500_000, "2.5M")]
)
def test_format_tokens(value, expected):
    assert format_tokens(value) == expected


def test_renderer_drops_events_it_does_not_show():
    from agentfmt.events import StreamDelta

    assert TextRenderer(verbosity=Verbosity.NORMAL, color=False).render(StreamDelta()) is None
    assert MarkdownRenderer().render(StreamDelta()) is None
    assert JsonRenderer().render(StreamDelta()) is not None
