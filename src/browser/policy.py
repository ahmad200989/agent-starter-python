"""Tool exposure, domain policy, and compact result formatting."""

from __future__ import annotations

from urllib.parse import urlparse

from livekit.agents import mcp

# Read-only MCP tools are called through BrowserAgent's guarded browser_read tool.
READ_TOOLS = frozenset(
    {
        "browser_snapshot",
        "browser_find",
        "browser_console_messages",
        "browser_network_requests",
        "browser_network_request",
        "browser_wait_for",
        "browser_get_config",
    }
)

# Mutating/interaction tools are invoked only through Jarvis's approval gate.
WRITE_TOOLS = frozenset(
    {
        "browser_navigate",
        "browser_navigate_back",
        "browser_click",
        "browser_type",
        "browser_fill_form",
        "browser_select_option",
        "browser_press_key",
        "browser_hover",
        "browser_drag",
        "browser_drop",
        "browser_handle_dialog",
        "browser_file_upload",
        "browser_tabs",
        "browser_resize",
        "browser_close",
    }
)

# Arbitrary code execution is deliberately never exposed to the agent.
EXCLUDED_TOOLS = frozenset({"browser_run_code_unsafe", "browser_evaluate"})

MAX_RESULT_CHARS = 2800

# A page snapshot is read at most once per page, so keep enough of it for the
# model to see result links and element refs. The old 2800-character cap cut off
# just before search results, causing repeated reads and fresh searches.
MAX_SNAPSHOT_CHARS = 12000


def is_extended_tool(name: str) -> bool:
    """Return True for capability tools that are available on demand."""
    return (
        name.startswith("browser_")
        and name not in READ_TOOLS
        and name not in WRITE_TOOLS
        and name not in EXCLUDED_TOOLS
    )


def is_exposed_tool(name: str) -> bool:
    return name in READ_TOOLS


def compact_result(ctx: mcp.MCPToolResultContext) -> str:
    """Keep MCP results small enough for a voice agent's context window."""
    parts: list[str] = []
    for block in ctx.result.content:
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
        elif getattr(block, "type", None) == "image":
            parts.append("[image omitted]")
        else:
            parts.append(str(block))

    text = "\n".join(parts).strip() or "No output."
    limit = (
        MAX_SNAPSHOT_CHARS if ctx.tool_name == "browser_snapshot" else MAX_RESULT_CHARS
    )
    if len(text) > limit:
        return text[:limit].rstrip() + "\n... [truncated]"
    return text


def url_host(url: str) -> str | None:
    """Return the normalized hostname of an http(s) URL, or None."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    return parsed.hostname.lower().rstrip(".")


def domain_allowed(host: str | None, allowed_domains: set[str]) -> bool:
    """Match a host against exact domains and their subdomains."""
    if not host:
        return False
    return any(
        host == domain or host.endswith(f".{domain}")
        for domain in allowed_domains
        if domain
    )
