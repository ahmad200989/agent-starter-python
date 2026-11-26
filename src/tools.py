import asyncio
import logging

from langchain_community.tools import DuckDuckGoSearchRun
from livekit.agents import RunContext, function_tool

logger = logging.getLogger(__name__)

_SEARCH_TIMEOUT_SECONDS = 10


@function_tool
async def search_web(context: RunContext, query: str):
    """
    Use this tool to search the web for information related to the given query.
    """
    try:
        search = DuckDuckGoSearchRun(backend="duckduckgo")
        # DuckDuckGoSearchRun.run is synchronous. Calling it directly from this
        # coroutine blocks the agent's event loop, which stops audio frames from
        # reaching the voice pipeline and makes Jarvis appear deaf while the
        # request is slow.
        result = await asyncio.wait_for(
            asyncio.to_thread(search.run, tool_input=query),
            timeout=_SEARCH_TIMEOUT_SECONDS,
        )
        logger.info(f"Web search result for query '{query}': {result}")
        return result
    except Exception as e:
        logger.exception(f"Web search failed for query '{query}': {e}")
        raise
