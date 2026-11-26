"""Per-session state for browser control."""

from __future__ import annotations

import time
from collections.abc import Awaitable
from dataclasses import dataclass, field
from typing import Any, Callable

from livekit.agents import AgentSession
from livekit.agents.llm import ChatMessage

APPROVAL_TTL_SECONDS = 300

# Browser tools that make the current page snapshot stale. The read guard uses
# this counter to allow one inspection per page instead of repeated snapshots.
PAGE_CHANGE_TOOLS = frozenset(
    {
        "browser_navigate",
        "browser_navigate_back",
        "browser_click",
        "browser_press_key",
        "browser_fill_form",
        "browser_type",
        "browser_drag",
        "browser_drop",
        "browser_file_upload",
        "browser_handle_dialog",
        "browser_tabs",
        "browser_new_window",
        "browser_incognito",
        "browser_settings",
        "browser_show_bookmarks",
        "browser_downloads",
        "browser_history",
    }
)


@dataclass
class PendingAction:
    version: int
    kind: str
    tool_name: str
    arguments: dict[str, Any]
    description: str
    user_message_count: int
    created_at: float = field(default_factory=time.monotonic)


@dataclass
class BrowserState:
    allowed_domains: set[str] = field(default_factory=set)
    pending: PendingAction | None = None
    next_version: int = 1
    audit: list[dict[str, Any]] = field(default_factory=list)
    page_epoch: int = 0

    def stage(self, **kwargs: Any) -> PendingAction:
        pending = PendingAction(version=self.next_version, **kwargs)
        self.next_version += 1
        self.pending = pending
        return pending

    def record(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        approved: bool,
        confirmed: bool = False,
        description: str = "",
    ) -> None:
        self.audit.append(
            {
                "tool": tool_name,
                "url": arguments.get("url"),
                "target": arguments.get("target"),
                "key": arguments.get("key"),
                "action": arguments.get("action"),
                "arguments": dict(arguments),
                "direction": arguments.get("direction"),
                "close_existing": arguments.get("close_existing"),
                "description": description,
                "approved": approved,
                "confirmed": confirmed,
                "at": time.time(),
            }
        )
        if tool_name in PAGE_CHANGE_TOOLS:
            self.page_epoch += 1
        if len(self.audit) > 100:
            del self.audit[:-100]


@dataclass
class JarvisData:
    """Session-scoped state shared by Jarvis and the browser specialist."""

    browser: BrowserState = field(default_factory=BrowserState)
    build_browser: Callable[..., Awaitable[Any]] | None = None
    # The live browser backend is kept for the whole session so the visible
    # window survives handoffs back to Jarvis and can be reused on the next
    # request. It is closed by the job shutdown callback, not on agent exit.
    browser_session: Any | None = None


def count_user_messages(session: AgentSession[Any]) -> int:
    """Count committed user turns, used to prove approval came after review."""
    return sum(
        1
        for item in session.history.items
        if isinstance(item, ChatMessage) and item.role == "user"
    )
