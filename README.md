<a href="https://livekit.io/">
  <img src="./.github/assets/livekit-mark.png" alt="LiveKit logo" width="100" height="100">
</a>

# LiveKit Agents starter for Python

A starter project for building voice AI apps with [LiveKit Agents for Python](https://github.com/livekit/agents) and [LiveKit Cloud](https://cloud.livekit.io/).

## Getting started

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), which manages Python and the project's dependencies.

1. Install the [LiveKit CLI](https://docs.livekit.io/intro/basics/cli/) and sign in to LiveKit Cloud:

   - **macOS:** `brew install livekit-cli`
   - **Linux:** `curl -sSL https://get.livekit.io/cli | bash`
   - **Windows:** `winget install LiveKit.LiveKitCLI`

   Sign up for a free [LiveKit Cloud](https://cloud.livekit.io/) account if you don't have one, then link it to the CLI:

   ```console
   lk cloud auth
   ```

1. Create your project from this starter:

   ```console
   lk agent init my-agent --template agent-starter-python
   ```

1. Talk to your agent. Run it in your terminal and speak into your microphone:

   ```console
   cd my-agent
   lk agent console
   ```

   If you didn't let `lk agent init` install dependencies, run `uv sync` first.

## What's included

The starter includes:

- A simple [voice AI assistant](https://docs.livekit.io/agents/start/voice-ai/) to extend and customize.
- A voice pipeline built on [LiveKit Inference](https://docs.livekit.io/agents/models/inference/), which gives you access to [models](https://docs.livekit.io/agents/models/) from top labs with no extra configuration:
  - The default LLM is Gemma 4 31B, an open-weight model [hosted by LiveKit](https://docs.livekit.io/agents/models/llm/livekit/) and tuned for voice AI.
  - The default TTS is [Fish Audio S2.1 Pro](https://docs.livekit.io/agents/models/tts/fishaudio/), an expressive and cost-effective voice.
  - More than 50 other models are available from OpenAI, Cartesia, Deepgram, and other providers.
  - [Realtime models](https://docs.livekit.io/agents/models/realtime/) such as OpenAI GPT-Live. Many other models are available through the [plugin ecosystem](https://docs.livekit.io/agents/models/#plugins).
- [Expressive mode](https://docs.livekit.io/agents/models/tts/expressive/), on by default, so your agent's voice carries emotion and pacing that fit the conversation.
- [Keyterms](https://docs.livekit.io/agents/models/stt/keyterms/), on by default, so speech recognition gets your names, brands, and jargon right, including names it picks up during the conversation, like a caller's.
- [LiveKit Turn Detector](https://docs.livekit.io/agents/logic/turns/turn-detector/), which knows when the user has finished speaking, in 14 languages.
- [Adaptive interruption handling](https://docs.livekit.io/agents/logic/turns/adaptive-interruption-handling/), which tells a real interruption from an "uh-huh" or background noise, so your agent doesn't stop talking when it shouldn't.
- [Background voice cancellation](https://docs.livekit.io/transport/media/noise-cancellation/).
- Session transcripts, traces, and recordings from LiveKit [Agent Observability](https://docs.livekit.io/testing/observability/).
- [Simulations](https://docs.livekit.io/testing/simulations/) that test full conversations with your agent, run in CI on every merge to `main`.
- A `Dockerfile` for [deploying to LiveKit Cloud](https://docs.livekit.io/deploy/agents/).

The starter works with any [custom web or mobile frontend](https://docs.livekit.io/frontends/) or with [telephony](https://docs.livekit.io/telephony/).

## Run the agent

The `lk agent console`, `lk agent dev`, and `lk agent debugger` commands run your agent on your own machine. To talk to it in your terminal:

```console
lk agent console
```

To connect it to LiveKit Cloud so a frontend, a phone call, or the [Agent Console](https://docs.livekit.io/testing/agent-console/) can reach it:

```console
lk agent dev
```

To let a coding agent or a script test it one text turn at a time, use the [agent debugger](https://docs.livekit.io/testing/debugger/). Each turn prints the agent's reply along with the tool calls and handoffs behind it:

```console
lk agent debugger start
lk agent debugger say "Hi, what can you do?"
lk agent debugger stop
```

In production, run the agent directly:

```console
uv run src/agent.py start
```

## Frontends and telephony

Pair the agent with a prebuilt frontend starter, or add telephony:

| Platform | Link | Description |
|----------|----------|-------------|
| **Web** | [`livekit-examples/agent-starter-react`](https://github.com/livekit-examples/agent-starter-react) | Web voice AI assistant with React & Next.js |
| **iOS/macOS** | [`livekit-examples/agent-starter-swift`](https://github.com/livekit-examples/agent-starter-swift) | Native iOS, macOS, and visionOS voice AI assistant |
| **Flutter** | [`livekit-examples/agent-starter-flutter`](https://github.com/livekit-examples/agent-starter-flutter) | Cross-platform voice AI assistant app |
| **React Native** | [`livekit-examples/voice-assistant-react-native`](https://github.com/livekit-examples/voice-assistant-react-native) | Native mobile app with React Native & Expo |
| **Android** | [`livekit-examples/agent-starter-android`](https://github.com/livekit-examples/agent-starter-android) | Native Android app with Kotlin & Jetpack Compose |
| **Web Embed** | [`livekit-examples/agent-starter-embed`](https://github.com/livekit-examples/agent-starter-embed) | Voice AI widget for any website |
| **Telephony** | [Documentation](https://docs.livekit.io/telephony/) | Add inbound or outbound calling to your agent |

For more options, see the [frontend guide](https://docs.livekit.io/frontends/).

## Testing and debugging

Simulations run full multi-turn conversations between a simulated user and your agent on LiveKit Cloud, then judge each transcript. The scenarios live in [`scenarios.yaml`](scenarios.yaml). Run them locally with the CLI:

```console
lk agent simulate text --scenarios scenarios.yaml
```

The `Simulations` workflow in [`.github/workflows/simulations.yml`](.github/workflows/simulations.yml) runs the same file on every merge to `main`, and on demand from the Actions tab. It doesn't run on every pull request push because each run uses real inference. See the [simulations guide](https://docs.livekit.io/testing/simulations/) for how to write scenarios and read results.

To check a change turn by turn without a live session, use the [agent debugger](https://docs.livekit.io/testing/debugger/) shown in [Run the agent](#run-the-agent).

To debug a running agent, open it in the [Agent Console](https://docs.livekit.io/testing/agent-console/). It shows events, tool calls, and model timing as you talk to the agent. To stream logs from a deployed agent, run `lk agent logs`.

## Voice

Jarvis's active voice is locked in [`src/voice_config.py`](src/voice_config.py). It uses `gemini-3.8-live` through the direct Google plugin with voice `Charon`, the lowest-pitch clearly male voice from the live auditions in [`voice_samples/google`](voice_samples/google/README.txt). The agent instructions ask for measured British butler diction. The earlier `en-gb-concierge-1` setting was rejected because it sounded too high/feminine in the live room; every `en-GB` voice measured high in the same realtime audition. This is a temporary fallback because LiveKit Inference credits and the OpenAI account credits were both exhausted. The previously auditioned OpenAI `ash` voice remains the preferred voice if OpenAI billing is restored; see [`voice_samples/realtime`](voice_samples/realtime/README.txt). The model consumes microphone audio and publishes speech frames directly; there is no separate STT, LLM, or TTS stage, so responses start streaming as soon as the provider produces audio. Set `GOOGLE_API_KEY` in `.env.local`; usage is billed to that Google account instead of LiveKit Inference.

If the opening line stalls before audio starts, Jarvis interrupts that generation and retries it instead of waiting for the frontend to disconnect. Likewise, if Gemini hears a user turn but never starts a reply, Jarvis asks once for a response rather than leaving the user in silence.

If a provider returns a permanent billing/quota error, the supervisor logs it once and stops restarting the session instead of looping.

## Browser control

Jarvis uses `search_web` for quick spoken facts and a small browser tool surface for everything on screen: `browser_search`, `browser_open`, `browser_read`, `browser_act`, `browser_print`, `browser_translate`, `browser_text`, `browser_control`, `browser_window`, and `browser_enable_extended`. `browser_read` is guarded to one inspection per page, and the raw Playwright read tools are never exposed to the model. The browser tools are attached to the main agent before the session starts. A handoff would rebuild the realtime provider connection, which adds several seconds of silence and can clip the agent's sentences, so browser tasks never hand off.

Ask Jarvis to "search the web for X" and it opens a real results page in a visible browser window on your laptop, leaving it open so you can see it. Nothing opens at session start: the Playwright process and browser window launch only on your first browser command. `browser_search` handles the search URL; `browser_open` is for a site you name directly. Follow-up commands such as "open the first link" use the page already on screen — Jarvis inspects it once and clicks without stopping for a confirmation.

`browser_control` handles window-level commands through the visible browser's own shortcuts: a new window keeps current windows open unless you explicitly say to close them, plus incognito/private windows, zoom, settings, bookmarks, downloads, history, and DuckDuckGo home/search. These act on the real browser UI, not just on a page. Once launched, the browser process stays open for the whole conversation and closes when the job ends.

`browser_print` opens the real print dialog with Control+P and, on the print command, presses the focused Print button. `browser_translate` opens Google Translate on the page currently on screen in the language you name. `browser_text` highlights the exact words you give, copies that same text to the clipboard, and can copy text you highlighted yourself when you omit the words. It pastes into the field you have focused, or into a field you name by ref; it can also copy and paste in one command. All three wait for the real tool result before Jarvis reports success, and pressing Print still goes through the spoken approval gate when that mode is enabled.

For latency, Gemini Live's built-in VAD owns turn boundaries and interruptions, as in JarvisV3. LiveKit's separate `TurnDetector` and STT endpointing are not used. Consecutive utterances have no added delay, so reply audio streams as soon as it arrives. Tool behavior is set to `BLOCKING`, so Jarvis waits for the real tool result before reporting an action as done.

Browser actions run immediately by default. Set `JARVIS_BROWSER_REQUIRE_APPROVAL=1` to restore the stricter read-back-and-confirm gate, where navigations, clicks, submits, and window changes wait for a fresh spoken approval.

Safety rules for Phase 0:

- Browsers are headed (visible) by default with an isolated profile and no unrestricted file access. Set `JARVIS_BROWSER_HEADLESS=1` on servers with no display; the deployed image does this for you.
- Without CDP, Jarvis only controls its own Playwright window, so "close other windows" never touches your personal browser windows.
- `browser_run_code_unsafe` and `browser_evaluate` are never exposed.
- `localhost`, `127.0.0.1`, and `duckduckgo.com` are pre-approved; change this with `JARVIS_BROWSER_ALLOWED_DOMAINS`.
- Advanced network, storage, PDF, tracing, and testing tools stay hidden until the user asks for them via `browser_enable_extended`.

To control your own Chromium-based browser, including the DuckDuckGo Browser, start it with remote debugging enabled and set `JARVIS_BROWSER_CDP_ENDPOINT=http://localhost:9222`. Jarvis attaches over CDP and skips the isolated and headless flags in that mode. Alternatively, set `JARVIS_BROWSER_EXECUTABLE_PATH` to launch a specific browser executable instead of Playwright's bundled Chromium. `JARVIS_BROWSER_PROCESS_HINTS` overrides which visible windows Jarvis is allowed to control.

Locally, the MCP server starts with `npx` using the version pinned in `src/browser/config.py`, and `.env.local` sets `JARVIS_BROWSER_HEADLESS=0` so the window appears on your screen. The `Dockerfile` installs the same version globally and sets `JARVIS_BROWSER_MCP_COMMAND=playwright-mcp` plus `JARVIS_BROWSER_HEADLESS=1` for headless deployment. Simulations use a deterministic mock backend, so `scenarios.yaml` never visits real sites.

## Using coding agents

This project works with coding agents like [Claude Code](https://claude.com/product/claude-code), [Cursor](https://www.cursor.com/), and [Codex](https://openai.com/codex/).

**Agent skills.** Install LiveKit's [agent skills](https://docs.livekit.io/reference/developer-tools/agent-skills/), which teach your coding agent to build, debug, test, and deploy LiveKit agents:

```console
lk skills install
```

To get the latest skills, run `lk skills update`.

**`AGENTS.md`.** Teaches your coding agent LiveKit's best practices for workflows, handoffs, and testing, and has it check its changes with the [agent debugger](https://docs.livekit.io/testing/debugger/).

For more, see the [coding agents guide](https://docs.livekit.io/intro/coding-agents/).

## Using this template for your own project

After you create your own project from this template:

- **Commit `uv.lock`.** The template doesn't track it, but your project should, for reproducible builds. If you deploy to LiveKit Cloud, commit `livekit.toml` too.
- **Commit the agent skills** and `skills-lock.json`, if you installed them in the project.
- **Add repository secrets.** Add `LIVEKIT_URL`, `LIVEKIT_API_KEY`, and `LIVEKIT_API_SECRET` as [repository secrets](https://docs.github.com/en/actions/how-tos/writing-workflows/choosing-what-your-workflow-does/using-secrets-in-github-actions) so the simulations can run in CI.

## Deploying to production

To deploy the agent to LiveKit Cloud, see the [deployment guide](https://docs.livekit.io/deploy/agents/).

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
