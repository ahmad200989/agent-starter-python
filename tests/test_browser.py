"""Deterministic checks for the browser handoff, approval gate, and policy."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import pytest
from livekit.agents import NOT_GIVEN, ChatContext
from livekit.agents.llm import ToolError

from agent import Assistant
from browser import (
    BrowserState,
    JarvisData,
    build_browser_agent,
    build_mock_browser_agent,
)
from browser.agent import (
    _PRINT_ACTIONS,
    _TEXT_ACTIONS,
    SharedToolset,
    _language_code,
    _normalize_action_arguments,
    _normalize_choice,
    build_browser_instructions,
)
from browser.backend import LazyMCPBrowserBackend
from browser.config import (
    PLAYWRIGHT_MCP_VERSION,
    allowed_domains_from_env,
    external_browser_enabled,
    mcp_command,
    require_approval,
)
from browser.policy import (
    MAX_INSPECTION_CHARS,
    compact_result,
    domain_allowed,
    is_exposed_tool,
    is_extended_tool,
    url_host,
)
from browser.window import _action_to_show_command


@dataclass
class FakeReply:
    instructions: str
    tool_choice: str | None


@dataclass
class FakeSession:
    history: ChatContext
    userdata: Any = None
    replies: list[FakeReply] = field(default_factory=list)

    def generate_reply(
        self, *, instructions: str, tool_choice: str | None = None
    ) -> None:
        self.replies.append(
            FakeReply(instructions=instructions, tool_choice=tool_choice)
        )


class FakeRunContext:
    def __init__(self, session: FakeSession) -> None:
        self.session = session
        self.interruptions_disallowed = False
        self.filler_calls: list[tuple[Any, ...]] = []

    @asynccontextmanager
    async def with_filler(self, *args: Any, **_kwargs: Any):
        self.filler_calls.append(args)
        yield

    def disallow_interruptions(self) -> None:
        self.interruptions_disallowed = True


def _context(
    *, userdata: Any = None, history: ChatContext | None = None
) -> FakeRunContext:
    session = FakeSession(history=history or ChatContext.empty(), userdata=userdata)
    return FakeRunContext(session)


def test_assistant_visible_toolset_stays_small() -> None:
    assistant = Assistant()
    assert {tool.id for tool in assistant.tools} == {"search_web"}


@pytest.mark.asyncio
async def test_assistant_attaches_browser_tools_without_handoff() -> None:
    browser_agent = await build_mock_browser_agent()
    browser_tools = [
        tool
        for tool in browser_agent.tools
        if getattr(tool, "id", None) not in {"browser_finish"}
    ]
    assistant = Assistant(browser_tools=browser_tools, require_browser_approval=False)

    ids = {tool.id for tool in assistant.tools}
    assert "search_web" in ids
    assert {
        "browser_search",
        "browser_open",
        "browser_act",
        "browser_read",
        "browser_print",
        "browser_translate",
        "browser_text",
        "browser_control",
    } <= ids
    assert not ({"browser_find", "browser_snapshot"} & ids)
    assert "control_browser" not in ids
    assert "browser_finish" not in ids


@pytest.mark.asyncio
async def test_assistant_exposes_approval_tools_when_required() -> None:
    """Approval-sensitive actions stay on the main agent, never a handoff."""
    browser_agent = await build_mock_browser_agent(require_approval=True)
    browser_tools = [
        tool
        for tool in browser_agent.tools
        if getattr(tool, "id", None) != "browser_finish"
    ]
    assistant = Assistant(browser_tools=browser_tools, require_browser_approval=True)

    ids = {tool.id for tool in assistant.tools}
    assert {"browser_stage_submit", "confirm_browser_action"} <= ids
    assert "browser_finish" not in ids


@pytest.mark.asyncio
async def test_assistant_prompt_includes_browser_rules() -> None:
    browser_agent = await build_mock_browser_agent()
    assistant = Assistant(
        browser_tools=browser_agent.tools, require_browser_approval=False
    )

    prompt = assistant.instructions.lower()
    assert "open the first link" in prompt
    assert "open only the first result" in prompt
    assert "browser_search" in prompt
    assert "browser_read" in prompt
    assert "a repeat read on an unchanged page returns" in prompt
    assert "cached refs" in prompt
    assert "never use search_web after a browser search" in prompt
    assert "do not call browser_open with the url" in prompt
    assert "browser_navigate_back" in prompt
    assert "browser_history_forward" in prompt
    assert "browser_tabs" in prompt
    assert "browser_window" in prompt
    assert "browser_control" in prompt
    assert "browser_print" in prompt
    assert "browser_translate" in prompt
    assert "browser_text" in prompt
    assert "copy_paste" in prompt
    assert "incognito" in prompt
    assert "close_existing" in prompt
    assert "show_all_bookmarks" not in prompt
    assert "show_bookmarks" in prompt
    assert "duckduckgo_home" in prompt
    assert "alt+arrowright" in prompt
    assert "do not open the browser until the user asks" in prompt
    assert '{"target": "e205"}' in prompt
    assert "bare html tag" in prompt


@pytest.mark.asyncio
async def test_build_browser_agent_defers_playwright_until_browser_command(
    monkeypatch,
) -> None:
    starts: list[str] = []
    navigations: list[dict[str, Any]] = []

    async def navigate(arguments: dict[str, Any]) -> str:
        navigations.append(arguments)
        return "Opened example.com"

    async def fake_start(
        _self: LazyMCPBrowserBackend,
    ) -> tuple[object, object, dict[str, Any]]:
        starts.append("start")
        return object(), object(), {"browser_navigate": navigate}

    monkeypatch.setattr(LazyMCPBrowserBackend, "_start_mcp", fake_start)

    agent = await build_browser_agent(require_approval=False)

    assert isinstance(agent.backend, LazyMCPBrowserBackend)
    assert starts == []
    assert agent.backend.extended_toolset is None

    result = await agent.browser_open(_context(), "https://example.com")

    assert starts == ["start"]
    assert navigations == [{"url": "https://example.com"}]
    assert "Opened example.com" in result


@pytest.mark.asyncio
async def test_lazy_browser_backend_closes_server_and_rejects_late_calls() -> None:
    class FakeToolset:
        def __init__(self) -> None:
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True

    class FakeServer:
        def __init__(self) -> None:
            self.close_count = 0

        async def aclose(self) -> None:
            self.close_count += 1

    calls: list[dict[str, Any]] = []

    async def navigate(arguments: dict[str, Any]) -> str:
        calls.append(arguments)
        return "Opened example.com"

    core = FakeToolset()
    server = FakeServer()

    async def starter() -> tuple[object, object, dict[str, Any]]:
        return core, FakeToolset(), {"browser_navigate": navigate}

    backend = LazyMCPBrowserBackend(_starter=starter)
    backend._server = server

    result = await backend.call("browser_navigate", {"url": "https://example.com"})
    await backend.close()

    assert result == "Opened example.com"
    assert calls == [{"url": "https://example.com"}]
    assert core.closed is True
    assert server.close_count == 1

    with pytest.raises(ToolError, match="browser session has ended"):
        await backend.call("browser_navigate", {"url": "https://example.com"})


@pytest.mark.asyncio
async def test_mock_browser_agent_exposes_one_guarded_read_tool() -> None:
    agent = await build_mock_browser_agent()
    ids = {tool.id for tool in agent.tools}

    assert "browser_read" in ids
    assert not ({"browser_find", "browser_snapshot"} & ids)


@pytest.mark.asyncio
async def test_browser_read_inspects_page_once_until_it_changes() -> None:
    agent = await build_mock_browser_agent()
    ctx = _context()
    browser_read = next(tool for tool in agent.tools if tool.id == "browser_read")

    first = await browser_read(ctx)
    repeated = await browser_read(ctx)

    assert "Full name" in first
    assert "Cached inspection of the current page" in repeated
    assert "Use an exact ref below" in repeated
    assert [call["tool"] for call in agent._backend.calls] == ["browser_snapshot"]

    agent._backend.inspected = False
    agent._state.record("browser_click", {}, approved=True)
    third = await browser_read(ctx)

    assert "Full name" in third
    assert [call["tool"] for call in agent._backend.calls] == [
        "browser_snapshot",
        "browser_snapshot",
    ]


@pytest.mark.asyncio
async def test_agent_handoff_does_not_close_shared_browser_toolset() -> None:
    class Inner:
        def __init__(self) -> None:
            self.id = "inner"
            self.closed = False
            self.tools: list[Any] = []

        async def setup(self):
            return self

        async def aclose(self) -> None:
            self.closed = True

    inner = Inner()
    shared = SharedToolset(inner)  # type: ignore[arg-type]

    assert shared.tools is inner.tools
    await shared.setup()
    await shared.aclose()  # what LiveKit does when the browser agent hands off

    assert inner.closed is False


@pytest.mark.asyncio
async def test_browser_read_uses_playwright_find_text_argument() -> None:
    agent = await build_mock_browser_agent()
    ctx = _context()
    browser_read = next(tool for tool in agent.tools if tool.id == "browser_read")

    result = await browser_read(ctx, "Python")

    assert "Full name" in result
    assert agent._backend.calls == [
        {"tool": "browser_find", "arguments": {"text": "Python"}}
    ]


def test_assistant_inherits_session_model_so_handoffs_keep_a_model() -> None:
    # Provider nodes belong to the AgentSession, so an agent handed off inside
    # that session keeps using its LLM, STT, and TTS.
    assert Assistant().llm is NOT_GIVEN


def test_snapshot_results_keep_enough_context_for_element_refs() -> None:
    result = SimpleNamespace(
        tool_name="browser_snapshot",
        result=SimpleNamespace(content=[SimpleNamespace(text="x" * 20000)]),
    )

    output = compact_result(result)  # type: ignore[arg-type]

    assert output.startswith("x" * MAX_INSPECTION_CHARS)
    assert output.endswith("[truncated]")


def test_policy_exposes_only_safe_and_extended_tools() -> None:
    assert is_exposed_tool("browser_snapshot")
    assert is_exposed_tool("browser_find")
    assert not is_exposed_tool("browser_navigate")
    assert not is_exposed_tool("browser_run_code_unsafe")
    assert not is_exposed_tool("browser_evaluate")

    assert is_extended_tool("browser_cookie_set")
    assert not is_extended_tool("browser_new_window")
    assert not is_extended_tool("browser_incognito")
    assert not is_extended_tool("browser_zoom")
    assert not is_extended_tool("browser_settings")
    assert not is_extended_tool("browser_show_bookmarks")
    assert not is_extended_tool("browser_print")
    assert not is_extended_tool("browser_clipboard")
    assert not is_extended_tool("browser_click")
    assert not is_extended_tool("browser_navigate_back")
    assert not is_extended_tool("browser_run_code_unsafe")
    assert not is_extended_tool("browser_evaluate")


def test_domain_matching_normalizes_and_includes_subdomains() -> None:
    assert url_host("https://Example.COM:8443/page?q=1") == "example.com"
    assert url_host("ftp://example.com") is None
    assert domain_allowed("example.com", {"example.com"})
    assert domain_allowed("docs.example.com", {"example.com"})
    assert not domain_allowed("notexample.com", {"example.com"})


def test_config_launches_visible_isolated_browser_by_default(monkeypatch) -> None:
    monkeypatch.setenv("JARVIS_BROWSER_MCP_COMMAND", "npx")
    monkeypatch.delenv("JARVIS_BROWSER_HEADLESS", raising=False)

    command, args = mcp_command()

    assert command == "npx"
    assert args[:2] == ["-y", f"@playwright/mcp@{PLAYWRIGHT_MCP_VERSION}"]
    # Headed is the default: the user must see the page on their laptop.
    assert "--headless" not in args
    assert "--isolated" in args
    assert "--config" in args

    monkeypatch.setenv("JARVIS_BROWSER_HEADLESS", "1")
    assert "--headless" in mcp_command()[1]

    monkeypatch.setenv("JARVIS_BROWSER_HEADLESS", "0")
    assert "--headless" not in mcp_command()[1]

    monkeypatch.setenv("JARVIS_BROWSER_MCP_COMMAND", "playwright-mcp")
    assert mcp_command()[0] == "playwright-mcp"


def test_config_can_attach_to_an_external_chromium_browser(monkeypatch) -> None:
    monkeypatch.setenv("JARVIS_BROWSER_MCP_COMMAND", "npx")
    monkeypatch.setenv("JARVIS_BROWSER_CDP_ENDPOINT", "http://localhost:9222")
    monkeypatch.setenv("JARVIS_BROWSER_HEADLESS", "1")

    command, args = mcp_command()

    assert command == "npx"
    assert external_browser_enabled() is True
    assert args[args.index("--cdp-endpoint") + 1] == "http://localhost:9222"
    assert "--isolated" not in args
    assert "--headless" not in args

    monkeypatch.setenv("JARVIS_BROWSER_CDP_ENDPOINT", "")
    assert external_browser_enabled() is False
    assert "--isolated" in mcp_command()[1]


def test_config_can_launch_a_specific_browser_executable(monkeypatch) -> None:
    monkeypatch.setenv("JARVIS_BROWSER_MCP_COMMAND", "npx")
    monkeypatch.delenv("JARVIS_BROWSER_CDP_ENDPOINT", raising=False)
    monkeypatch.setenv(
        "JARVIS_BROWSER_EXECUTABLE_PATH", "C:/Program Files/DuckDuckGo/DuckDuckGo.exe"
    )

    command, args = mcp_command()

    assert command == "npx"
    assert args[args.index("--executable-path") + 1].endswith("DuckDuckGo.exe")
    assert "--isolated" in args


def test_approval_mode_defaults_to_immediate(monkeypatch) -> None:
    monkeypatch.delenv("JARVIS_BROWSER_REQUIRE_APPROVAL", raising=False)
    assert require_approval() is False

    monkeypatch.setenv("JARVIS_BROWSER_REQUIRE_APPROVAL", "1")
    assert require_approval() is True

    monkeypatch.setenv("JARVIS_BROWSER_REQUIRE_APPROVAL", "0")
    assert require_approval() is False


def test_allowed_domains_from_env(monkeypatch) -> None:
    monkeypatch.setenv(
        "JARVIS_BROWSER_ALLOWED_DOMAINS", " Example.COM , .Shop.Example.com "
    )
    assert allowed_domains_from_env() == {"example.com", "shop.example.com"}


@pytest.mark.asyncio
async def test_browser_open_stages_new_domain_and_waits_for_user() -> None:
    state = BrowserState(allowed_domains=set())
    agent = await build_mock_browser_agent(state=state, require_approval=True)
    ctx = _context()

    result = await agent.browser_open(ctx, "https://example.com/page")

    assert result is None
    assert state.pending is not None
    assert state.pending.description == "open example.com in the browser"
    assert agent._backend.calls == []
    assert "open example.com in the browser" in ctx.session.replies[0].instructions
    assert ctx.session.replies[0].tool_choice == "none"

    repeat = await agent.browser_open(ctx, "https://example.com/page")
    assert repeat is None
    assert state.pending is not None
    assert state.pending.version == 1
    assert agent._backend.calls == []
    assert len(ctx.session.replies) == 2


@pytest.mark.asyncio
async def test_confirm_requires_fresh_reply_then_runs_action() -> None:
    state = BrowserState(allowed_domains=set())
    agent = await build_mock_browser_agent(state=state, require_approval=True)
    ctx = _context()

    await agent.browser_open(ctx, "https://example.com/page")
    early = await agent.confirm_browser_action(ctx, version=1, user_confirmed=True)
    assert early is None
    assert "awaiting their answer" in ctx.session.replies[-1].instructions
    assert ctx.session.replies[-1].tool_choice == "none"
    assert agent._backend.calls == []

    ctx.session.history.add_message(role="user", content="Yes, open it")
    result = await agent.confirm_browser_action(ctx, version=1, user_confirmed=True)

    assert "Example Domain" in result
    assert ctx.interruptions_disallowed
    assert agent._backend.calls[0]["tool"] == "browser_navigate"
    assert state.audit[-1]["confirmed"] is True
    assert state.audit[-1]["description"] == "open example.com in the browser"
    assert "example.com" in state.allowed_domains
    assert state.pending is None


@pytest.mark.asyncio
async def test_approved_domain_navigates_without_extra_approval() -> None:
    state = BrowserState(allowed_domains={"example.com"})
    agent = await build_mock_browser_agent(state=state)
    ctx = _context()

    result = await agent.browser_open(ctx, "https://example.com/page")

    assert "Page title: Example Domain" in result
    assert state.pending is None
    assert state.audit[-1]["approved"] is True


@pytest.mark.asyncio
async def test_invalid_url_is_rejected_without_staging() -> None:
    agent = await build_mock_browser_agent()
    ctx = _context()

    with pytest.raises(ToolError, match="http"):
        await agent.browser_open(ctx, "ftp://example.com")

    assert agent._backend.calls == []


@pytest.mark.asyncio
async def test_browser_search_stages_visible_search_then_navigates() -> None:
    state = BrowserState(allowed_domains=set())
    agent = await build_mock_browser_agent(state=state, require_approval=True)
    ctx = _context()

    result = await agent.browser_search(ctx, "latest python news")

    assert result is None
    assert state.pending is not None
    assert state.pending.description == (
        "search the web for latest python news in the browser"
    )
    url = state.pending.arguments["url"]
    assert "duckduckgo.com" in url
    assert "latest+python+news" in url
    assert agent._backend.calls == []

    ctx.session.history.add_message(role="user", content="Yes, search")
    await agent.confirm_browser_action(ctx, version=1, user_confirmed=True)

    assert agent._backend.calls[0]["tool"] == "browser_navigate"
    assert state.pending is None


@pytest.mark.asyncio
async def test_browser_search_navigates_directly_for_allowed_domain() -> None:
    state = BrowserState(allowed_domains={"duckduckgo.com"})
    agent = await build_mock_browser_agent(state=state)
    ctx = _context()

    result = await agent.browser_search(ctx, "coffee")

    assert "Page title: python news at DuckDuckGo" in result
    assert state.pending is None
    assert ctx.filler_calls == []
    assert agent._backend.calls[0]["arguments"]["url"].endswith("q=coffee")


@pytest.mark.asyncio
async def test_browser_act_gates_changes_and_rejects_unsafe_tools() -> None:
    state = BrowserState(allowed_domains={"example.com"})
    agent = await build_mock_browser_agent(state=state, require_approval=True)
    ctx = _context()

    with pytest.raises(ToolError, match="not permitted"):
        await agent.browser_act(ctx, "browser_run_code_unsafe", {}, "read")

    with pytest.raises(ToolError, match="read tool"):
        await agent.browser_act(ctx, "browser_find", {"query": "form"}, "read")

    result = await agent.browser_act(
        ctx,
        "browser_fill_form",
        {"fields": [{"name": "name", "value": "Alex Morgan"}]},
        "change",
        "submit the contact form",
    )

    assert result is None
    assert "submit the contact form" in ctx.session.replies[-1].instructions
    assert state.pending is not None
    assert state.pending.tool_name == "browser_fill_form"
    assert agent._backend.calls == []


@pytest.mark.asyncio
async def test_local_form_fill_does_not_need_approval() -> None:
    state = BrowserState(allowed_domains={"example.com"})
    agent = await build_mock_browser_agent(state=state)
    ctx = _context()

    result = await agent.browser_act(
        ctx,
        "browser_fill_form",
        {"fields": [{"name": "email", "value": "alex@example.com"}]},
        "read",
        "fill the contact form fields",
    )

    assert "Mock form action completed" in result
    assert state.pending is None
    assert agent._backend.calls[-1]["tool"] == "browser_fill_form"


def test_browser_action_arguments_are_repaired_from_cached_refs() -> None:
    snapshot = (
        '- combobox "Search privately" [ref=e17]\n'
        '- link "Python News - Example Site" [ref=e131]\n'
        '- button "Submit" [ref=e9]\n'
    )

    empty_click = _normalize_action_arguments(
        "browser_click", {}, snapshot, "Open the first link"
    )
    bare_tag = _normalize_action_arguments(
        "browser_click", {"target": "h3"}, snapshot, "Open the first link"
    )
    stale_ref = _normalize_action_arguments(
        "browser_click", {"ref": "f5e131"}, snapshot
    )
    empty_type = _normalize_action_arguments(
        "browser_type",
        {"index": 0, "text_to_type": "LiveKit Cloud"},
        snapshot,
    )
    selector = _normalize_action_arguments(
        "browser_click",
        {"selector": "getByRole('link', { name: 'Python News' })"},
        snapshot,
    )
    element_label = _normalize_action_arguments(
        "browser_click", {"element": "Submit"}, snapshot
    )

    assert empty_click == {"target": "e131"}
    assert bare_tag == {"target": "e131"}
    assert stale_ref == {"target": "e131"}
    assert empty_type == {"target": "e17", "text": "LiveKit Cloud"}
    assert selector == {"target": "getByRole('link', { name: 'Python News' })"}
    assert element_label == {"target": "e9"}
    assert _normalize_action_arguments("browser_press_key", {"keyName": "Enter"}) == {
        "key": "Enter"
    }
    assert _normalize_action_arguments("browser_press_key", {"key": "forward"}) == {
        "key": "Alt+ArrowRight"
    }
    assert _normalize_action_arguments("browser_press_key", {"key": "redo"}) == {
        "key": "Control+y"
    }


@pytest.mark.asyncio
async def test_browser_act_supports_tabs_and_history_aliases() -> None:
    state = BrowserState(allowed_domains={"duckduckgo.com"})
    agent = await build_mock_browser_agent(state=state)
    ctx = _context()

    await agent.browser_search(ctx, "python news")

    back_result = await agent.browser_act(
        ctx, "browser_history_back", {}, "change", "undo the page navigation"
    )
    assert "Navigated back" in back_result
    assert any(call["tool"] == "browser_navigate_back" for call in agent._backend.calls)

    forward_result = await agent.browser_act(
        ctx, "browser_history_forward", {}, "change", "redo the page navigation"
    )
    forward_call = next(
        call
        for call in agent._backend.calls
        if call["tool"] == "browser_press_key"
        and call["arguments"].get("key") == "Alt+ArrowRight"
    )
    assert "completed" in forward_result
    assert forward_call["arguments"] == {"key": "Alt+ArrowRight"}

    tab_result = await agent.browser_act(
        ctx,
        "browser_tabs",
        {"action": "new", "url": "https://example.com"},
        "change",
        "open a new tab",
    )
    tab_call = next(
        call for call in agent._backend.calls if call["tool"] == "browser_tabs"
    )
    assert tab_call["arguments"] == {
        "action": "new",
        "url": "https://example.com",
    }
    assert "tab" in tab_result.lower()
    assert any(item.get("action") == "new" for item in state.audit)


@pytest.mark.asyncio
async def test_browser_window_tool_handles_mock_backend() -> None:
    agent = await build_mock_browser_agent()
    browser_window = next(tool for tool in agent.tools if tool.id == "browser_window")

    result = await browser_window(_context(), "maximize")

    assert result == "Mock browser window action completed: maximize."


@pytest.mark.asyncio
async def test_browser_control_opens_new_window_without_closing_others() -> None:
    state = BrowserState()
    agent = await build_mock_browser_agent(state=state, require_approval=False)
    ctx = _context()

    result = await agent.browser_control(ctx, "new_window")

    assert "windows stayed open" in result
    call = agent._backend.calls[-1]
    assert call["tool"] == "browser_new_window"
    assert call["arguments"] == {"close_existing": False}
    assert agent._backend.window_count == 2
    assert state.audit[-1]["close_existing"] is False
    assert state.pending is None


@pytest.mark.asyncio
async def test_browser_control_closes_other_windows_only_when_explicit() -> None:
    state = BrowserState()
    agent = await build_mock_browser_agent(state=state, require_approval=False)
    ctx = _context()

    result = await agent.browser_control(
        ctx,
        "new_window",
        url="https://example.com",
        close_existing=True,
    )

    assert "other window(s)" in result
    call = agent._backend.calls[-1]
    assert call["tool"] == "browser_new_window"
    assert call["arguments"]["close_existing"] is True
    assert call["arguments"]["url"] == "https://example.com"
    assert agent._backend.window_count == 1
    assert state.audit[-1]["close_existing"] is True
    assert "example.com" in state.allowed_domains


@pytest.mark.asyncio
async def test_browser_control_handles_incognito_zoom_and_ui_actions() -> None:
    state = BrowserState()
    agent = await build_mock_browser_agent(state=state, require_approval=False)
    ctx = _context()

    incognito = await agent.browser_control(ctx, "incognito")
    zoom = await agent.browser_control(ctx, "zoom", direction="out")
    settings = await agent.browser_control(ctx, "settings")
    downloads = await agent.browser_control(ctx, "downloads")
    history = await agent.browser_control(ctx, "history")

    assert "incognito" in incognito.lower()
    assert agent._backend.incognito_open is True
    assert "zoom out" in zoom.lower()
    assert agent._backend.zoom_level == "90%"
    assert "settings" in settings.lower()
    assert "downloads" in downloads.lower()
    assert "history" in history.lower()
    assert [call["tool"] for call in agent._backend.calls] == [
        "browser_incognito",
        "browser_zoom",
        "browser_settings",
        "browser_downloads",
        "browser_history",
    ]
    assert {item["tool"] for item in state.audit} >= {
        "browser_incognito",
        "browser_zoom",
        "browser_settings",
        "browser_downloads",
        "browser_history",
    }


@pytest.mark.asyncio
async def test_browser_control_bookmarks_current_page_and_lists_all() -> None:
    state = BrowserState(allowed_domains={"example.com"})
    agent = await build_mock_browser_agent(state=state, require_approval=False)
    ctx = _context()

    await agent.browser_open(ctx, "https://example.com")
    added = await agent.browser_control(ctx, "add_bookmark")
    listed = await agent.browser_control(ctx, "show_bookmarks")

    assert "bookmark added" in added.lower()
    assert "1 bookmark(s)" in listed
    assert agent._backend.bookmarks == ["https://example.com"]
    assert [item["tool"] for item in state.audit][-2:] == [
        "browser_add_bookmark",
        "browser_show_bookmarks",
    ]


@pytest.mark.asyncio
async def test_browser_control_duckduckgo_commands_use_the_search_engine() -> None:
    state = BrowserState()
    agent = await build_mock_browser_agent(state=state, require_approval=False)
    ctx = _context()

    search = await agent.browser_control(ctx, "duckduckgo_search", query="python news")
    home = await agent.browser_control(ctx, "duckduckgo_home")

    assert "DuckDuckGo" in search
    assert "DuckDuckGo" in home
    navigations = [
        call["arguments"]["url"]
        for call in agent._backend.calls
        if call["tool"] == "browser_navigate"
    ]
    assert navigations[0].endswith("q=python+news")
    assert navigations[-1] == "https://duckduckgo.com/"
    assert "duckduckgo.com" in state.allowed_domains


@pytest.mark.asyncio
async def test_browser_control_stages_window_closing_when_approval_required() -> None:
    state = BrowserState()
    agent = await build_mock_browser_agent(state=state, require_approval=True)
    ctx = _context()

    result = await agent.browser_control(ctx, "new_window", close_existing=True)

    assert result is None
    assert agent._backend.calls == []
    assert state.pending is not None
    assert state.pending.tool_name == "browser_new_window"
    assert state.pending.arguments == {"close_existing": True}
    assert "close all other windows" in state.pending.description

    ctx.session.history.add_message(role="user", content="Yes, close them")
    confirmed = await agent.confirm_browser_action(ctx, 1, True)

    assert "new browser window" in confirmed.lower()
    assert agent._backend.window_count == 1
    assert state.pending is None


@pytest.mark.asyncio
async def test_browser_control_rejects_unknown_commands_and_non_web_urls() -> None:
    agent = await build_mock_browser_agent(require_approval=False)
    ctx = _context()

    with pytest.raises(ToolError, match="Unsupported browser control"):
        await agent.browser_control(ctx, "dance")

    with pytest.raises(ToolError, match="http"):
        await agent.browser_control(ctx, "new_window", url="ftp://example.com")

    assert agent._backend.calls == []


def test_window_action_commands() -> None:
    assert _action_to_show_command("minimize") == 6
    assert _action_to_show_command("maximise") == 3
    assert _action_to_show_command("focus") == 9

    with pytest.raises(ValueError, match="Unsupported window action"):
        _action_to_show_command("dance")


@pytest.mark.asyncio
async def test_browser_act_unwraps_nested_calls_and_repairs_missing_target() -> None:
    state = BrowserState(allowed_domains={"duckduckgo.com"})
    agent = await build_mock_browser_agent(state=state)
    ctx = _context()

    await agent.browser_search(ctx, "python news")

    result = await agent.browser_act(
        ctx,
        "browser_act",
        {
            "tool_name": "browser_click",
            "arguments": {},
            "reason": "open the first link",
        },
        "change",
        "open the first link",
    )

    assert "Mock click completed" in result
    click_call = next(
        call for call in agent._backend.calls if call["tool"] == "browser_click"
    )
    assert click_call["arguments"] == {"target": "e131"}
    click_audit = next(item for item in state.audit if item["tool"] == "browser_click")
    assert click_audit["target"] == "e131"


@pytest.mark.asyncio
async def test_browser_act_repairs_bare_tag_and_empty_type_target() -> None:
    state = BrowserState(allowed_domains={"duckduckgo.com"})
    agent = await build_mock_browser_agent(state=state)
    ctx = _context()

    await agent.browser_search(ctx, "python news")

    type_result = await agent.browser_act(
        ctx,
        "browser_type",
        {"text": "LiveKit Cloud"},
        "read",
        "type into the search box",
    )
    assert "Mock form action completed" in type_result
    assert agent._backend.calls[-1]["arguments"] == {
        "target": "e17",
        "text": "LiveKit Cloud",
    }

    await agent.browser_read(ctx)

    click_result = await agent.browser_act(
        ctx,
        "browser_click",
        {"target": "h3"},
        "change",
        "open the first link",
    )
    assert "Mock click completed" in click_result
    click_call = next(
        call for call in agent._backend.calls if call["tool"] == "browser_click"
    )
    assert click_call["arguments"] == {"target": "e131"}


@pytest.mark.asyncio
async def test_browser_act_converts_single_field_fill_form_to_type() -> None:
    state = BrowserState(allowed_domains={"example.com"})
    agent = await build_mock_browser_agent(state=state)
    ctx = _context()

    await agent.browser_open(ctx, "https://example.com")

    result = await agent.browser_act(
        ctx,
        "browser_fill_form",
        {"target": "e3", "value": "Alex Morgan"},
        "read",
        "fill the Full name field",
    )

    assert "Mock form action completed" in result
    type_call = next(
        call for call in agent._backend.calls if call["tool"] == "browser_type"
    )
    assert type_call["arguments"] == {"target": "e3", "text": "Alex Morgan"}
    assert not any(call["tool"] == "browser_fill_form" for call in agent._backend.calls)


@pytest.mark.asyncio
async def test_confirmed_submit_hands_control_back_to_assistant() -> None:
    state = BrowserState(allowed_domains={"example.com"})
    agent = await build_mock_browser_agent(state=state, require_approval=True)
    ctx = _context()

    staged = await agent.browser_stage_submit(
        ctx, "submit the contact form for Alex Morgan"
    )
    assert staged is None
    assert agent._backend.calls == []
    assert "confirm_browser_action" in {tool.id for tool in agent.tools}
    assert (
        "submit the contact form for Alex Morgan"
        in ctx.session.replies[-1].instructions
    )
    assert ctx.session.replies[-1].tool_choice == "none"

    ctx.session.history.add_message(role="user", content="Yes, send it")
    outcome = await agent.confirm_browser_action(ctx, version=1, user_confirmed=True)

    assert isinstance(outcome, Assistant)
    assert "submit the contact form" in outcome._on_enter_reply


@pytest.mark.asyncio
async def test_browser_finish_hands_control_back_to_assistant() -> None:
    agent = await build_mock_browser_agent()
    ctx = _context()

    outcome = await agent.browser_finish(ctx, "Opened example.com.")

    assert isinstance(outcome, Assistant)
    assert outcome._on_enter_reply == "Opened example.com."


@pytest.mark.asyncio
async def test_browser_finish_refuses_while_approval_is_pending() -> None:
    state = BrowserState(allowed_domains=set())
    agent = await build_mock_browser_agent(state=state, require_approval=True)
    ctx = _context()
    await agent.browser_open(ctx, "https://example.com")

    outcome = await agent.browser_finish(ctx, "Nothing happened.")

    assert outcome is None
    assert state.pending is not None
    assert ctx.session.replies[-1].tool_choice == "none"


@pytest.mark.asyncio
async def test_control_browser_hands_off_to_browser_agent() -> None:
    assistant = Assistant()
    sentinel = object()
    captured: dict[str, Any] = {}

    async def builder(chat_ctx, *, state):
        captured["chat_ctx"] = chat_ctx
        captured["state"] = state
        return sentinel

    state = BrowserState(allowed_domains={"example.com"})
    data = JarvisData(browser=state, build_browser=builder)
    ctx = _context(userdata=data)

    new_agent, result = await assistant.control_browser(ctx, "open example.com")

    assert new_agent is sentinel
    assert captured["state"] is state
    assert isinstance(captured["chat_ctx"], ChatContext)
    assert "open example.com" in result


@pytest.mark.asyncio
async def test_control_browser_reports_unavailable_browser() -> None:
    assistant = Assistant()

    async def unavailable_builder(chat_ctx, *, state):
        return None

    data = JarvisData(browser=BrowserState(), build_browser=unavailable_builder)
    ctx = _context(userdata=data)

    with pytest.raises(ToolError, match="browser is unavailable"):
        await assistant.control_browser(ctx, "open example.com")


@pytest.mark.asyncio
async def test_immediate_mode_opens_new_domain_without_approval() -> None:
    state = BrowserState(allowed_domains=set())
    agent = await build_mock_browser_agent(state=state, require_approval=False)
    ctx = _context()

    result = await agent.browser_open(ctx, "https://example.com")

    assert "Page title: Example Domain" in result
    assert state.pending is None
    assert agent._backend.calls[0]["tool"] == "browser_navigate"
    assert ctx.session.replies == []
    assert "example.com" in state.allowed_domains
    assert state.audit[-1]["approved"] is True


@pytest.mark.asyncio
async def test_immediate_mode_search_navigates_without_approval() -> None:
    state = BrowserState(allowed_domains=set())
    agent = await build_mock_browser_agent(state=state, require_approval=False)
    ctx = _context()

    result = await agent.browser_search(ctx, "latest python news")

    assert "Page title: python news at DuckDuckGo" in result
    assert state.pending is None
    assert ctx.session.replies == []
    assert "duckduckgo.com" in agent._backend.calls[0]["arguments"]["url"]


@pytest.mark.asyncio
async def test_immediate_mode_clicks_link_without_approval() -> None:
    state = BrowserState(allowed_domains={"duckduckgo.com"})
    agent = await build_mock_browser_agent(state=state, require_approval=False)
    ctx = _context()

    result = await agent.browser_act(
        ctx, "browser_click", {"element": "first result"}, "read"
    )

    assert "Mock form action completed" in result
    assert state.pending is None
    assert ctx.session.replies == []
    assert agent._backend.calls[0]["tool"] == "browser_click"


@pytest.mark.asyncio
async def test_invalid_effect_is_normalized_instead_of_failing_the_turn() -> None:
    agent = await build_mock_browser_agent(require_approval=False)
    ctx = _context()

    result = await agent.browser_act(
        ctx, "browser_click", {"element": "first result"}, "none"
    )

    assert "Mock form action completed" in result
    assert agent._backend.calls[0]["tool"] == "browser_click"


def test_immediate_mode_prompt_does_not_ask_for_approval() -> None:
    immediate = build_browser_instructions(require_approval=False).lower()
    strict = build_browser_instructions(require_approval=True).lower()

    assert "needs the user's approval" not in immediate
    assert "confirm_browser_action" not in immediate
    assert "needs the user's approval" in strict
    assert "open the first link" in immediate
    assert "browser window is closed at session start" in immediate


def test_search_engine_is_pre_approved() -> None:
    assert "duckduckgo.com" in allowed_domains_from_env()


def test_default_browser_command_is_npx() -> None:
    if os.name == "nt":
        pytest.skip("Checked explicitly on non-Windows platforms")
    # The command may be overridden by the environment; this asserts the flag
    # contract when the caller has not selected a dedicated deployment binary.
    command, args = mcp_command()
    if command == "npx":
        assert args[0] == "-y"


def test_new_browser_action_choices_are_normalized() -> None:
    assert _normalize_choice("Ctrl+P", _PRINT_ACTIONS) == "open"
    assert _normalize_choice("press print", _PRINT_ACTIONS) == "print"
    assert _normalize_choice("highlight", _TEXT_ACTIONS) == "select"
    assert _normalize_choice("copy and paste", _TEXT_ACTIONS) == "copy_paste"
    assert _language_code("Spanish") == "es"
    assert _language_code("Japanese") == "ja"
    assert _language_code("zh-TW") == "zh-tw"

    with pytest.raises(ToolError, match="Unsupported action"):
        _normalize_choice("dance", _PRINT_ACTIONS)
    with pytest.raises(ToolError, match="Unsupported translation language"):
        _language_code("Klingon")


@pytest.mark.asyncio
async def test_browser_print_opens_dialog_then_approves_real_print() -> None:
    state = BrowserState(allowed_domains=set())
    agent = await build_mock_browser_agent(state=state, require_approval=True)
    ctx = _context()

    opened = await agent.browser_print(ctx, "open")

    assert "print dialog opened" in opened.lower()
    assert agent._backend.print_actions == ["open"]
    assert state.pending is None
    assert ctx.session.replies == []

    staged = await agent.browser_print(ctx, "print")

    assert staged is None
    assert agent._backend.print_actions == ["open"]
    assert state.pending is not None
    assert state.pending.tool_name == "browser_print"
    assert state.pending.arguments == {"action": "print"}
    assert "press the browser Print button" in ctx.session.replies[-1].instructions
    assert ctx.session.replies[-1].tool_choice == "none"

    ctx.session.history.add_message(role="user", content="Yes, print it")
    result = await agent.confirm_browser_action(ctx, 1, True)

    assert "Print button pressed" in result
    assert agent._backend.print_actions == ["open", "print"]
    assert state.pending is None
    assert state.audit[-1]["confirmed"] is True


@pytest.mark.asyncio
async def test_browser_print_runs_immediately_when_approval_is_off() -> None:
    state = BrowserState()
    agent = await build_mock_browser_agent(state=state, require_approval=False)
    ctx = _context()

    result = await agent.browser_print(ctx, "print")

    assert "Print button pressed" in result
    assert agent._backend.print_actions == ["print"]
    assert state.pending is None
    assert ctx.session.replies == []


@pytest.mark.asyncio
async def test_browser_translate_opens_google_translate_for_current_page() -> None:
    state = BrowserState(allowed_domains={"example.com"})
    agent = await build_mock_browser_agent(state=state, require_approval=False)
    ctx = _context()

    await agent.browser_open(ctx, "https://example.com/story")
    result = await agent.browser_translate(ctx, "Spanish")

    assert "Page title: Example Domain" in result
    navigation = next(
        call
        for call in agent._backend.calls
        if call["tool"] == "browser_navigate"
        and "translate.google.com" in call["arguments"]["url"]
    )
    url = navigation["arguments"]["url"]
    assert url.startswith("https://translate.google.com/translate?")
    assert "tl=es" in url
    assert quote("https://example.com/story", safe="") in url
    assert any(
        item.get("description") == "translate the current page to Spanish"
        for item in state.audit
    )


@pytest.mark.asyncio
async def test_browser_translate_stages_new_translation_domain() -> None:
    state = BrowserState(allowed_domains={"example.com"})
    agent = await build_mock_browser_agent(state=state, require_approval=True)
    ctx = _context()

    await agent.browser_open(ctx, "https://example.com/story")
    navigations_before = sum(
        call["tool"] == "browser_navigate" for call in agent._backend.calls
    )
    result = await agent.browser_translate(ctx, "Spanish")

    assert result is None
    assert agent._backend.calls[-1]["tool"] == "browser_snapshot"
    assert (
        sum(call["tool"] == "browser_navigate" for call in agent._backend.calls)
        == navigations_before
    )
    assert state.pending is not None
    assert state.pending.tool_name == "browser_navigate"
    assert "translate.google.com" in state.pending.arguments["url"]
    assert ctx.session.replies[-1].tool_choice == "none"

    ctx.session.history.add_message(role="user", content="Yes, translate it")
    confirmed = await agent.confirm_browser_action(ctx, 1, True)

    assert "Opened" in confirmed
    assert "translate.google.com" in agent._backend.current_url
    assert "translate.google.com" in state.allowed_domains
    assert state.pending is None


@pytest.mark.asyncio
async def test_browser_text_selects_copies_and_pastes_exact_text() -> None:
    state = BrowserState(allowed_domains={"example.com"})
    agent = await build_mock_browser_agent(state=state, require_approval=True)
    ctx = _context()

    await agent.browser_open(ctx, "https://example.com/story")
    selected = await agent.browser_text(
        ctx, "highlight", "illustrative examples", target="e1"
    )

    assert "Selected" in selected
    assert agent._backend.selected_text == "illustrative examples"
    evaluation = next(
        call for call in agent._backend.calls if call["tool"] == "browser_evaluate"
    )
    assert evaluation["arguments"]["target"] == "e1"
    assert "illustrative examples" in evaluation["arguments"]["function"]

    copied = await agent.browser_text(ctx, "copy", "illustrative examples")

    assert "copy completed" in copied.lower()
    assert agent._backend.clipboard_text == "illustrative examples"
    copy_call = next(
        call
        for call in agent._backend.calls
        if call["tool"] == "browser_clipboard"
        and call["arguments"].get("action") == "copy"
    )
    assert copy_call["arguments"]["text"] == "illustrative examples"

    pasted = await agent.browser_text(ctx, "paste")

    assert "paste completed" in pasted.lower()
    assert agent._backend.paste_count == 1
    assert state.pending is None
    assert ctx.session.replies == []


@pytest.mark.asyncio
async def test_browser_text_copy_paste_uses_one_command() -> None:
    agent = await build_mock_browser_agent()
    ctx = _context()

    result = await agent.browser_text(ctx, "copy and paste", "Example Domain")

    assert "copy completed" in result.lower()
    assert "paste completed" in result.lower()
    assert agent._backend.selected_text == "Example Domain"
    assert agent._backend.clipboard_text == "Example Domain"
    assert agent._backend.paste_count == 1
    assert [call["tool"] for call in agent._backend.calls] == [
        "browser_evaluate",
        "browser_clipboard",
        "browser_clipboard",
    ]
    copy_call = agent._backend.calls[1]
    assert copy_call["arguments"] == {
        "action": "copy",
        "text": "Example Domain",
    }


@pytest.mark.asyncio
async def test_browser_text_requires_text_for_selection_and_selection_for_copy() -> (
    None
):
    agent = await build_mock_browser_agent()
    ctx = _context()

    with pytest.raises(ToolError, match="exact text"):
        await agent.browser_text(ctx, "select")
    assert agent._backend.calls == []

    with pytest.raises(ToolError, match="No text is highlighted"):
        await agent.browser_text(ctx, "copy")
    assert [call["tool"] for call in agent._backend.calls] == ["browser_evaluate"]


@pytest.mark.asyncio
async def test_browser_text_does_not_copy_missing_text() -> None:
    agent = await build_mock_browser_agent()
    agent._backend.missing_texts = ["Not on this page"]
    ctx = _context()

    with pytest.raises(ToolError, match="not found"):
        await agent.browser_text(ctx, "copy", "Not on this page")

    assert agent._backend.clipboard_text == ""
    assert all(call["tool"] != "browser_clipboard" for call in agent._backend.calls)


@pytest.mark.asyncio
async def test_browser_text_copies_user_highlighted_text_without_text_arg() -> None:
    agent = await build_mock_browser_agent()
    agent._backend.user_selection = "my hand-picked phrase"
    ctx = _context()

    result = await agent.browser_text(ctx, "copy")

    assert "copy completed" in result.lower()
    assert agent._backend.clipboard_text == "my hand-picked phrase"
    read_call = next(
        call for call in agent._backend.calls if call["tool"] == "browser_evaluate"
    )
    assert read_call["arguments"]["element"] == "Jarvis selection read"
    copy_call = next(
        call
        for call in agent._backend.calls
        if call["tool"] == "browser_clipboard"
        and call["arguments"].get("action") == "copy"
    )
    assert copy_call["arguments"]["text"] == "my hand-picked phrase"


@pytest.mark.asyncio
async def test_browser_text_paste_focuses_target_before_pasting() -> None:
    agent = await build_mock_browser_agent()
    agent._backend.clipboard_text = "queued text"
    ctx = _context()

    result = await agent.browser_text(ctx, "paste", target="e5")

    assert "paste completed" in result.lower()
    assert [call["tool"] for call in agent._backend.calls] == [
        "browser_click",
        "browser_clipboard",
    ]
    assert agent._backend.calls[0]["arguments"] == {"target": "e5"}
    assert agent._backend.calls[1]["arguments"] == {"action": "paste"}
    assert agent._backend.paste_count == 1
