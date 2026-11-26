import asyncio
import time

import pytest

import tools


class _SlowSearch:
    def __init__(self, backend: str) -> None:
        self.backend = backend

    def run(self, tool_input: str) -> str:
        # Long enough that the event loop must keep running while this tool is in flight.
        time.sleep(0.2)
        return f"result:{tool_input}"


@pytest.mark.asyncio
async def test_search_web_does_not_block_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools, "DuckDuckGoSearchRun", _SlowSearch)

    loop_ticks = 0
    done = asyncio.Event()

    async def ticker() -> None:
        nonlocal loop_ticks
        while not done.is_set():
            loop_ticks += 1
            await asyncio.sleep(0.01)

    ticker_task = asyncio.create_task(ticker())
    search_task = asyncio.create_task(tools.search_web(None, "latest news"))

    try:
        await asyncio.sleep(0.05)
        assert loop_ticks > 0, "search_web blocked the agent event loop"
        assert await asyncio.wait_for(search_task, timeout=1) == "result:latest news"
    finally:
        done.set()
        await ticker_task
