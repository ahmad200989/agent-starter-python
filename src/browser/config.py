"""Configuration for the Playwright MCP server used by Jarvis."""

from __future__ import annotations

import os
from pathlib import Path

MCP_CONFIG_PATH = Path(__file__).with_name("mcp_config.json")
PLAYWRIGHT_MCP_VERSION = "0.0.86"

# DuckDuckGo is pre-approved because it is where browser_search goes by default.
DEFAULT_ALLOWED_DOMAINS = "localhost,127.0.0.1,duckduckgo.com"

# Where browser_search takes the user when they ask to "search the web". The
# results page is left visible on screen so the user can watch the search.
SEARCH_URL_TEMPLATE = "https://duckduckgo.com/?q={query}"
DUCKDUCKGO_HOME_URL = "https://duckduckgo.com/"


def _env_flag(name: str, *, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def mcp_command() -> tuple[str, list[str]]:
    """Return the command and arguments used to launch the Playwright MCP server.

    Local development uses npx. Deployments can set
    ``JARVIS_BROWSER_MCP_COMMAND=playwright-mcp`` when the server is installed
    globally in the agent image.

    The browser is headed by default so the user can actually see the pages
    Jarvis opens on their laptop. Headless deployments (no display) must opt in
    with ``JARVIS_BROWSER_HEADLESS=1``; the Dockerfile does this for us.
    """
    command = os.getenv("JARVIS_BROWSER_MCP_COMMAND")
    if not command:
        command = "npx.cmd" if os.name == "nt" else "npx"

    args = (
        ["-y", f"@playwright/mcp@{PLAYWRIGHT_MCP_VERSION}"]
        if command in {"npx", "npx.cmd"}
        else []
    )

    # An external CDP endpoint lets Jarvis drive the user's real Chromium-based
    # browser (Chrome, Edge, or DuckDuckGo Browser) instead of its own isolated
    # automation profile. Set it after launching that browser with
    # --remote-debugging-port=9222.
    cdp_endpoint = os.getenv("JARVIS_BROWSER_CDP_ENDPOINT", "").strip()
    executable_path = os.getenv("JARVIS_BROWSER_EXECUTABLE_PATH", "").strip()
    flags = ["--ignore-roots"]
    if cdp_endpoint:
        flags.extend(["--cdp-endpoint", cdp_endpoint])
    else:
        flags.append("--isolated")
        if executable_path:
            # Lets Jarvis launch a specific Chromium-based browser, including the
            # DuckDuckGo Browser, instead of Playwright's bundled Chromium.
            flags.extend(["--executable-path", executable_path])
    if _env_flag("JARVIS_BROWSER_HEADLESS", default=False) and not cdp_endpoint:
        flags.insert(0, "--headless")

    return command, [*args, *flags, "--config", str(MCP_CONFIG_PATH)]


def external_browser_enabled() -> bool:
    """Whether Jarvis is attached to a user-owned browser over CDP."""
    return bool(os.getenv("JARVIS_BROWSER_CDP_ENDPOINT", "").strip())


def require_approval() -> bool:
    """Whether browser actions need a spoken confirmation before running.

    Local desktop use defaults to immediate execution so Jarvis acts on a
    command in one turn. Set ``JARVIS_BROWSER_REQUIRE_APPROVAL=1`` to restore
    the read-back-and-confirm safety gate.
    """
    return _env_flag("JARVIS_BROWSER_REQUIRE_APPROVAL", default=False)


def allowed_domains_from_env() -> set[str]:
    """Read the session's pre-approved domains from the environment."""
    raw = os.getenv("JARVIS_BROWSER_ALLOWED_DOMAINS", DEFAULT_ALLOWED_DOMAINS)
    return {host.strip().lower().lstrip(".") for host in raw.split(",") if host.strip()}
