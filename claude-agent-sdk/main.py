import asyncio
from agentfmt import PrettyPrinter, Verbosity
from claude_agent_sdk import query, ClaudeAgentOptions


async def main():
    printer = PrettyPrinter(verbosity=Verbosity.NORMAL)
    async for message in query(
        prompt="Find and fix the bug in main.rs",
        options=ClaudeAgentOptions(allowed_tools=["Read", "Edit", "Bash"]),
    ):
        printer.print(message)  # readable output instead of raw dataclass reprs

    print(f"\n{printer.stats.summary()}")


asyncio.run(main())
