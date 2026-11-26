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

# Window-level commands that are handled by Jarvis, not by raw MCP exposure.
# Keeping them explicit stops is_extended_tool() from treating them as advanced
# tools that can bypass approval, auditing, and timeouts.
CONTROL_TOOLS = frozenset(
    {
        "browser_new_window",
        "browser_incognito",
        "browser_zoom",
        "browser_settings",
        "browser_add_bookmark",
        "browser_show_bookmarks",
        "browser_downloads",
        "browser_history",
        "browser_print",
        "browser_clipboard",
    }
)

# Arbitrary code execution is deliberately never exposed to the agent.
EXCLUDED_TOOLS = frozenset({"browser_run_code_unsafe", "browser_evaluate"})

MANAGED_TOOLS = READ_TOOLS | WRITE_TOOLS | CONTROL_TOOLS | EXCLUDED_TOOLS

MAX_RESULT_CHARS = 2800

# Inspections need enough text for the model to see result links and element
# refs. The old 2800-character cap on browser_find cut off just before the first
# result link, so clicks and typing had no usable target and the model looped.
MAX_INSPECTION_CHARS = 12000


def is_extended_tool(name: str) -> bool:
    """Return True for capability tools that are available on demand."""
    return name.startswith("browser_") and name not in MANAGED_TOOLS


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
        MAX_INSPECTION_CHARS
        if ctx.tool_name in {"browser_snapshot", "browser_find"}
        else MAX_RESULT_CHARS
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
