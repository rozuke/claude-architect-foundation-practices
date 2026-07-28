# agentfmt

Human-readable parsing and formatting for [Claude Agent SDK](https://docs.claude.com/en/api/agent-sdk/overview) message streams.

The SDK yields dataclasses whose `repr` is exhaustive and unreadable — a single
run prints thinking signatures, cache-token breakdowns, and UUIDs before you
find the one line you cared about. `agentfmt` parses that stream into
normalized events and renders them as text, Markdown, or JSON.

**Before** — `print(message)`:

```
SystemMessage(subtype='init', data={'type': 'system', 'subtype': 'init', 'cwd': '/home/…', 'session_id': 'bf9838c8-…', 'tools': ['Task', 'Bash', …], 'mcp_servers': [], 'model': 'claude-sonnet-5', …})
AssistantMessage(content=[ThinkingBlock(thinking='', signature='EqACCokBCBAYAipAN/azLxT8JmCF03…')], model='claude-sonnet-5', parent_tool_use_id=None, error=None, usage={'input_tokens': 2, …})
AssistantMessage(content=[ToolUseBlock(id='toolu_01EY5dJr3f16fKeFuGL9CwAj', name='Bash', input={'command': 'find . -name "main.rs"', 'description': 'Locate main.rs'})], model='claude-sonnet-5', …)
```

**After** — `pretty_print(message)`:

```
● Session claude-sonnet-5  · 10 tools · default · ~/Documents/projects/python/claude-agent-sdk
⚒ Bash  find . -name "main.rs" -not -path "*/target/*" 2>/dev/null
  → ./main.rs
⚒ Read  /main.rs
  ✗ File does not exist. Note: your current working directory is /home/rozuke/…
⚒ Read  .../claude-agent-sdk/main.rs
  → 1	fn main() {  (+3 lines)
⚒ Edit  .../claude-agent-sdk/main.rs 'printlnna!("Hello, Wor!");' → 'println!("Hello, World!");'
  → The file /home/rozuke/…/main.rs has been updated successfully.
⚒ Bash  rustc main.rs -o /tmp/main_test 2>&1 && /tmp/main_test
  → Hello, World!

⏺ Found and fixed it. `main.rs` had a typo in the macro name.

✔ Done  15.1s · 6 turns · $0.14 · 12 in · 881 out · 80.8k cached
```

---

## Install

The library lives at `~/Documents/projects/python/lib/agentfmt` and has **no
runtime dependencies** — the parser is duck-typed, so it works with any
`claude-agent-sdk` version and with raw `stream-json` output.

Install it into each project's virtualenv in editable mode, so edits to the
library show up everywhere immediately:

```bash
# from inside a project that has its own .venv
pip install -e ~/Documents/projects/python/lib/agentfmt
```

Or pin it in a project's `requirements.txt`:

```
-e ../lib/agentfmt
```

Or, for a project that uses `pyproject.toml`:

```toml
[project]
dependencies = ["agentfmt"]

[tool.uv.sources]
agentfmt = { path = "../lib/agentfmt", editable = true }
```

<details>
<summary>No install at all (path hack)</summary>

```python
import sys
sys.path.insert(0, "/home/rozuke/Documents/projects/python/lib/agentfmt")
```

Fine for a scratch script, but prefer `pip install -e` for anything real.
</details>

Verify it worked:

```bash
python -c "import agentfmt; print(agentfmt.__version__)"
```

## Import and use

### The one-line change

Swap `print` for `pretty_print`:

```python
import asyncio
from claude_agent_sdk import query, ClaudeAgentOptions
from agentfmt import pretty_print


async def main():
    async for message in query(
        prompt="Find and fix the bug in main.rs",
        options=ClaudeAgentOptions(allowed_tools=["Read", "Edit", "Bash"]),
    ):
        pretty_print(message)


asyncio.run(main())
```

### Hand over the whole stream

`print_stream` consumes the iterator for you and returns run statistics:

```python
from agentfmt import print_stream, Verbosity

stats = await print_stream(
    query(prompt="Find and fix the bug in main.rs"),
    verbosity=Verbosity.VERBOSE,
)
print(stats.summary())
# ok · 15.1s · 6 turns · 5 tool calls · $0.14 · 12 in / 881 out · 1 tool errors
```

### Full control

`PrettyPrinter` holds the parser state, so keep one per run — it is what
matches tool results back to the calls that produced them:

```python
from agentfmt import PrettyPrinter, Verbosity

printer = PrettyPrinter(verbosity=Verbosity.VERBOSE, color=True, width=100)

async for message in query(prompt="..."):
    printer.print(message)

print(printer.stats.tool_calls)   # Counter({'Bash': 2, 'Read': 2, 'Edit': 1})
print(printer.stats.final_text)
```

### Capture instead of printing

```python
from agentfmt import format_messages, collect

# a list you already have
text = format_messages(messages, color=False)

# or drain a live stream into events + stats, printing nothing
events, stats = await collect(query(prompt="..."))
tool_names = [e.name for e in events if e.kind == "tool_call"]
```

## Verbosity

| Level | Shows |
|---|---|
| `Verbosity.QUIET` | The final answer and errors, nothing else |
| `Verbosity.NORMAL` *(default)* | Session header, tool calls with one-line results, assistant text, outcome |
| `Verbosity.VERBOSE` | Adds thinking blocks, full tool output, task/hook events, rate limits, per-model cost |
| `Verbosity.DEBUG` | Everything the parser produced, including stream deltas and token pings |

## Output formats

```python
format_messages(messages, renderer="text")      # default, ANSI colored
format_messages(messages, renderer="markdown")  # for logs, PR comments, files
format_messages(messages, renderer="json")      # one JSON object per event
```

`PrettyPrinter` options: `verbosity`, `renderer`, `color` (`None` auto-detects
a TTY and honors `NO_COLOR` / `FORCE_COLOR`), `width`, `max_output_lines`,
`ascii_only`, `show_ids`, `file`.

## Command line

Installing the package also puts an `agentfmt` command on your PATH. It reads
the CLI's newline-delimited JSON:

```bash
claude -p "fix the bug" --output-format stream-json --verbose | agentfmt
agentfmt run.jsonl -v --stats     # -v verbose, -vv debug
agentfmt run.jsonl -q             # just the answer
agentfmt run.jsonl -f json | jq 'select(.kind == "tool_call")'
```

Exits non-zero when the run itself failed, so it composes in scripts.

## Working with events directly

Rendering is optional — the parser is useful on its own for inspecting or
logging a run:

```python
from agentfmt import MessageParser, ToolCall, ToolOutput

parser = MessageParser()   # one per run: it correlates results to calls

for message in messages:
    for event in parser.parse(message):
        match event:
            case ToolCall(name=name, summary=summary):
                print(f"calling {name}: {summary}")
            case ToolOutput(is_error=True, name=name, content=content):
                print(f"{name} failed: {content}")
```

Every event carries `kind`, `session_id`, `uuid`, `parent_tool_use_id`
(set when it came from a subagent), `severity`, and `raw` — the original SDK
object, so nothing is lost by parsing.

Event types: `SessionStart`, `Thinking`, `AssistantText`, `UserText`,
`ToolCall`, `ToolOutput`, `TaskEvent`, `HookEvent`, `RateLimit`,
`StreamDelta`, `Notice`, `Result`.

Unrecognized message types degrade to a `Notice` rather than raising, so a new
SDK release will not break your script.

## Custom tools

Teach the formatter how to summarize your own or MCP tools:

```python
from agentfmt import register_tool_summarizer

register_tool_summarizer("Deploy", lambda inp: f"{inp['service']} → {inp['env']}")
# ⚒ Deploy  api → prod
```

MCP tools named `mcp__server__WebSearch` automatically reuse the `WebSearch`
summarizer; anything unregistered falls back to compact `key=value` pairs.

## Tests

```bash
cd ~/Documents/projects/python/lib/agentfmt
pip install -e ".[dev]"
pytest
```
