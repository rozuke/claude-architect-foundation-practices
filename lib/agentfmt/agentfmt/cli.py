"""``python -m agentfmt`` — format a stream-json transcript.

Reads the CLI's newline-delimited JSON (``claude -p ... --output-format
stream-json``) from a file or stdin and prints it readably.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator
from typing import IO, Any

from .printer import PrettyPrinter
from .render import Verbosity

__all__ = ["main"]


def _read_json_lines(stream: IO[str]) -> Iterator[Any]:
    """Yield one parsed object per non-blank line, skipping malformed ones."""
    for number, line in enumerate(stream, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError as exc:
            print(f"agentfmt: skipping line {number}: {exc}", file=sys.stderr)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentfmt",
        description="Format a Claude Agent SDK / CLI stream-json transcript for humans.",
        epilog="example: claude -p 'fix the bug' --output-format stream-json | agentfmt -v",
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="-",
        help="JSONL transcript file, or - for stdin (default: -)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="increase detail; repeatable (-v verbose, -vv debug)",
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="print only the final answer and errors"
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=("text", "markdown", "json"),
        default="text",
        help="output format (default: text)",
    )
    parser.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="colorize text output (default: auto)",
    )
    parser.add_argument(
        "--stats", action="store_true", help="print a one-line recap of the run at the end"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.quiet:
        verbosity = Verbosity.QUIET
    else:
        verbosity = Verbosity(min(Verbosity.NORMAL + args.verbose, Verbosity.DEBUG))

    kwargs: dict[str, Any] = {"verbosity": verbosity, "renderer": args.format}
    if args.format == "text":
        kwargs["color"] = {"auto": None, "always": True, "never": False}[args.color]

    printer = PrettyPrinter(**kwargs)
    stream = sys.stdin if args.input == "-" else open(args.input, encoding="utf-8")
    try:
        printer.print_all(_read_json_lines(stream))
    except BrokenPipeError:
        # Piped into head/less and the reader went away. Point stdout at
        # /dev/null so the interpreter's exit-time flush does not raise again.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except KeyboardInterrupt:
        return 130
    finally:
        if stream is not sys.stdin:
            stream.close()

    if args.stats:
        print(f"\n{printer.stats.summary()}", file=sys.stderr)
    return 1 if printer.stats.is_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
