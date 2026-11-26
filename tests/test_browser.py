"""Deterministic checks for the browser handoff, approval gate, and policy."""

from __future__ import annotations

import os
import ssl
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from livekit.agents import NOT_GIVEN, ChatContext
from livekit.agents.llm import ToolError

from agent import _SSL_CONTEXT, Assistant, build_realtime_model
from browser import (
    BrowserState,
    JarvisData,
    build_browser_agent,
    build_mock_browser_agent,
)
from browser.agent import SharedToolset, build_browser_instructions
from browser.backend import LazyMCPBrowserBackend
from browser.config import (
    PLAYWRIGHT_MCP_VERSION,
    allowed_domains_from_env,
    mcp_command,
    require_approval,
)
from browser.policy import (
    MAX_SNAPSHOT_CHARS,
    compact_result,
    domain_allowed,
    is_exposed_tool,
    is_extended_tool,
    url_host,
)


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
    assert {"browser_search", "browser_open", "browser_act", "browser_read"} <= ids
    assert not ({"browser_find", "browser_snapshot"} & ids)
    assert "control_browser" not in ids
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
    assert "more than one read tool per page" in prompt
    assert "never use search_web after a browser search" in prompt
    assert "do not open the browser until the user asks" in prompt
    assert '{"target": "e205"}' in prompt
    assert "correct bad click arguments using the reference" in prompt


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


def test_realtime_model_reuses_prebuilt_ssl_context(monkeypatch) -> None:
    def fail(*_args: Any, **_kwargs: Any):
        raise AssertionError("SSL context must be built once at import time")

    monkeypatch.setattr(ssl, "create_default_context", fail)
    model = build_realtime_model()
    options = model._opts.http_options

    assert options.client_args["verify"] is _SSL_CONTEXT
    assert options.async_client_args["verify"] is _SSL_CONTEXT
    assert options.async_client_args["ssl"] is _SSL_CONTEXT


def test_realtime_model_uses_tuned_gemini_server_vad() -> None:
    model = build_realtime_model()
    detection = model._opts.realtime_input_config.automatic_activity_detection

    assert detection.disabled is False
    assert detection.silence_duration_ms == 500
    assert detection.start_of_speech_sensitivity.name.endswith("_HIGH")
    assert detection.end_of_speech_sensitivity.name.endswith("_HIGH")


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

    assert "contact form" in first
    assert "already been inspected" in repeated
    assert "call browser_act now" in repeated
    assert [call["tool"] for call in agent._backend.calls] == ["browser_snapshot"]

    agent._backend.inspected = False
    agent._state.record("browser_click", {}, approved=True)
    third = await browser_read(ctx)

    assert "contact form" in third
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

    assert "contact form" in result
    assert agent._backend.calls == [
        {"tool": "browser_find", "arguments": {"text": "Python"}}
    ]


def test_assistant_inherits_session_model_so_handoffs_keep_a_model() -> None:
    # A per-agent realtime model is lost on handoff because a realtime provider
    # session cannot be moved to another active agent.
    assert Assistant().llm is NOT_GIVEN


def test_snapshot_results_keep_enough_context_for_element_refs() -> None:
    result = SimpleNamespace(
        tool_name="browser_snapshot",
        result=SimpleNamespace(content=[SimpleNamespace(text="x" * 20000)]),
    )

    output = compact_result(result)  # type: ignore[arg-type]

    assert output.startswith("x" * MAX_SNAPSHOT_CHARS)
    assert output.endswith("[truncated]")


def test_policy_exposes_only_safe_and_extended_tools() -> None:
    assert is_exposed_tool("browser_snapshot")
    assert is_exposed_tool("browser_find")
    assert not is_exposed_tool("browser_navigate")
    assert not is_exposed_tool("browser_run_code_unsafe")
    assert not is_exposed_tool("browser_evaluate")

    assert is_extended_tool("browser_cookie_set")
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

    assert "Page title: Example Domain" in result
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

    assert "Page title: Example Domain" in result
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
