"""Browser control for Jarvis, backed by the Playwright MCP server."""

from .agent import build_browser_agent, build_mock_browser_agent
from .config import allowed_domains_from_env
from .state import BrowserState, JarvisData

__all__ = [
    "BrowserState",
    "JarvisData",
    "allowed_domains_from_env",
    "build_browser_agent",
    "build_mock_browser_agent",
]
