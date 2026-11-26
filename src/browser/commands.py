"""Local browser commands that act on the real desktop browser window.

These are not raw MCP tools: Jarvis owns their names, policy, approval gate, and
audit record. The Playwright MCP backend dispatches them here after the browser
has been started, so the same tool surface works with Playwright's Chromium and
with a Chromium-based browser attached over CDP.
"""

from __future__ import annotations

import asyncio
from typing import Any

from .policy import CONTROL_TOOLS


async def run_local_command(tool_name: str, arguments: dict[str, Any]) -> str:
    """Run a Jarvis-owned browser command off the agent event loop."""
    if tool_name not in CONTROL_TOOLS:
        raise ValueError(f"{tool_name} is not a local browser command.")

    from . import window

    url = arguments.get("url")
    if url is not None and not isinstance(url, str):
        raise ValueError("The browser command URL must be a string.")
    url = url.strip() if url else None

    if tool_name == "browser_new_window":
        return await asyncio.to_thread(
            window.open_new_browser_window,
            url,
            close_existing=bool(arguments.get("close_existing", False)),
        )
    if tool_name == "browser_incognito":
        return await asyncio.to_thread(window.open_incognito_window, url)
    if tool_name == "browser_zoom":
        direction = str(arguments.get("direction") or "")
        return await asyncio.to_thread(window.zoom_browser, direction)
    if tool_name == "browser_settings":
        return await asyncio.to_thread(window.browser_ui_action, "settings")
    if tool_name == "browser_add_bookmark":
        return await asyncio.to_thread(window.browser_ui_action, "add_bookmark")
    if tool_name == "browser_show_bookmarks":
        return await asyncio.to_thread(window.browser_ui_action, "show_bookmarks")
    if tool_name == "browser_downloads":
        return await asyncio.to_thread(window.browser_ui_action, "downloads")
    if tool_name == "browser_history":
        return await asyncio.to_thread(window.browser_ui_action, "history")
    if tool_name == "browser_print":
        action = str(arguments.get("action") or "open").strip().casefold()
        if action in {"open", "dialog"}:
            return await asyncio.to_thread(window.open_browser_print_dialog)
        if action in {"print", "confirm", "press"}:
            return await asyncio.to_thread(window.press_browser_print_button)
        raise ValueError(f"Unsupported browser print action {action!r}.")
    if tool_name == "browser_clipboard":
        action = str(arguments.get("action") or "copy").strip().casefold()
        if action == "copy":
            text = arguments.get("text")
            exact_text = (
                text.strip() if isinstance(text, str) and text.strip() else None
            )
            return await asyncio.to_thread(window.copy_browser_selection, exact_text)
        if action == "paste":
            return await asyncio.to_thread(window.paste_browser_clipboard)
        raise ValueError(f"Unsupported browser clipboard action {action!r}.")

    raise ValueError(f"No implementation for local browser command {tool_name}.")


def is_local_command(tool_name: str) -> bool:
    """Return True for commands handled on the desktop instead of through MCP."""
    return tool_name in CONTROL_TOOLS


__all__ = ["CONTROL_TOOLS", "is_local_command", "run_local_command"]
