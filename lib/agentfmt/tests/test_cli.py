from __future__ import annotations

import json

from agentfmt.cli import main

WIRE_TRANSCRIPT = [
    {"type": "system", "subtype": "init", "model": "claude-opus-5", "tools": ["Bash"], "cwd": "/tmp"},
    {
        "type": "assistant",
        "message": {
            "model": "claude-opus-5",
            "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}],
        },
    },
    {
        "type": "user",
        "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "main.rs"}]},
    },
    {
        "type": "assistant",
        "message": {"model": "claude-opus-5", "content": [{"type": "text", "text": "All set."}]},
    },
    {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "duration_ms": 1200,
        "duration_api_ms": 1000,
        "num_turns": 2,
        "session_id": "s1",
        "total_cost_usd": 0.02,
        "usage": {"input_tokens": 10, "output_tokens": 20},
        "result": "All set.",
    },
]


def write_transcript(tmp_path, rows=WIRE_TRANSCRIPT):
    path = tmp_path / "run.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return str(path)


def test_cli_formats_a_transcript_file(tmp_path, capsys):
    assert main([write_transcript(tmp_path), "--color", "never"]) == 0
    out = capsys.readouterr().out
    assert "claude-opus-5" in out
    assert "Bash" in out and "ls" in out
    assert "All set." in out
    assert "Done" in out


def test_cli_reads_stdin(tmp_path, capsys, monkeypatch):
    import io
    import sys

    monkeypatch.setattr(
        sys, "stdin", io.StringIO("\n".join(json.dumps(row) for row in WIRE_TRANSCRIPT))
    )
    assert main(["-", "--color", "never"]) == 0
    assert "All set." in capsys.readouterr().out


def test_cli_quiet_prints_only_the_answer(tmp_path, capsys):
    main([write_transcript(tmp_path), "-q", "--color", "never"])
    assert capsys.readouterr().out.strip() == "All set."


def test_cli_json_format_round_trips(tmp_path, capsys):
    main([write_transcript(tmp_path), "-f", "json"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert [row["kind"] for row in rows][:2] == ["session_start", "tool_call"]


def test_cli_skips_malformed_lines(tmp_path, capsys):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"type": "system", "subtype": "init"}\nnot json\n', encoding="utf-8")
    assert main([str(path), "--color", "never"]) == 0
    assert "skipping line 2" in capsys.readouterr().err


def test_cli_exits_nonzero_on_a_failed_run(tmp_path, capsys):
    rows = [{**WIRE_TRANSCRIPT[-1], "is_error": True, "subtype": "error_during_execution"}]
    assert main([write_transcript(tmp_path, rows), "--color", "never"]) == 1


def test_cli_stats_flag(tmp_path, capsys):
    main([write_transcript(tmp_path), "--stats", "--color", "never"])
    assert "tool calls" in capsys.readouterr().err
