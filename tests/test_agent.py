import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import types as google_types
from livekit import rtc
from livekit.agents import AgentSession
from livekit.plugins.google import realtime as google_realtime

from agent import (
    Assistant,
    ParticipantRelinkCoordinator,
    build_realtime_model,
    build_room_options,
    participant_has_live_mic,
    prewarm_agent_process,
)
from voice_config import (
    REALTIME_API_VERSION,
    REALTIME_MODALITIES,
    REALTIME_MODEL,
    REALTIME_TOOL_BEHAVIOR,
    REALTIME_VOICE,
    voice_descriptor,
)


def use_test_google_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The direct plugin validates a key at construction; no network is used."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")


# Agent behavior is covered by the simulations in scenarios.yaml, which run full
# conversations against the agent on LiveKit Cloud (see README.md). The eval
# below is kept as an example of the in-process testing framework
# (https://docs.livekit.io/agents/start/testing/) for turn-level checks that
# don't need a live session. Uncomment it and run `uv run pytest` to use it.
#
# import textwrap
#
# import pytest
# from livekit.agents import AgentSession, inference, llm
#
# from agent import Assistant
#
#
# def _judge_llm() -> llm.LLM:
#     return inference.LLM(model="openai/gpt-4.1-mini")
#
#
# @pytest.mark.asyncio
# async def test_offers_assistance() -> None:
#     """Evaluation of the agent's friendly nature."""
#     async with (
#         _judge_llm() as judge_llm,
#         AgentSession() as session,
#     ):
#         await session.start(Assistant())
#
#         # Run an agent turn following the user's greeting
#         result = await session.run(user_input="Hello")
#
#         # Evaluate the agent's response for friendliness
#         await (
#             result.expect.next_event()
#             .is_message(role="assistant")
#             .judge(
#                 judge_llm,
#                 intent=textwrap.dedent(
#                     """\
#                     Greets the user in a friendly manner.
#
#                     Optional context that may or may not be included:
#                     - Offer of assistance with any request the user may have
#                     - Other small talk or chit chat is acceptable, so long as it is friendly and not too intrusive
#                     """
#                 ),
#             )
#         )
#
#         # Ensures there are no function calls or other unexpected events
#         result.expect.no_more_events()


def test_voice_config_is_locked_to_jarvis_realtime_voice() -> None:
    """The active Jarvis voice is the only source of truth."""
    assert REALTIME_MODEL == "gemini-3.8-live"
    assert REALTIME_VOICE == "Charon"
    assert REALTIME_MODALITIES == ["AUDIO"]
    assert REALTIME_API_VERSION == "v1beta"
    assert REALTIME_TOOL_BEHAVIOR == "BLOCKING"
    assert voice_descriptor() == "google/gemini-3.8-live:Charon"


def test_agent_instructions_lock_deep_british_male_delivery() -> None:
    """The chosen provider voice must be reinforced by the delivery prompt."""
    assistant = Assistant(browser_tools=[], require_browser_approval=False)
    instructions = assistant.instructions

    assert "deep, resonant, low-pitched British" in instructions
    assert "feminine" in instructions


def test_agent_instructions_address_caller_only_as_sir() -> None:
    """The caller's correct form of address must be locked into the persona."""
    assistant = Assistant(browser_tools=[], require_browser_approval=False)
    instructions = " ".join(assistant.instructions.lower().split())

    assert "address the caller only as sir" in instructions
    assert "never call the caller madam" in instructions
    assert '"sir" when addressing the caller' in instructions


def test_voice_config_does_not_contain_rejected_voices() -> None:
    """Rejected placeholders must not creep back into the locked config."""
    source = (
        Path(__file__).resolve().parents[1] / "src" / "voice_config.py"
    ).read_text()

    assert "9626c31c-bec5-4cca-baa8-f8ba9e84c8bc" not in source
    assert "cartesia/sonic-3" not in source
    assert "astra" not in source
    assert "draco" not in source
    assert "deepgram/aura-2" not in source
    assert "odysseus" not in source
    assert "orion" not in source


def test_prewarm_marks_the_job_process_ready() -> None:
    """TLS warmup runs in the isolated job process, not on the first turn."""
    proc = SimpleNamespace(userdata={})

    prewarm_agent_process(proc)

    assert proc.userdata["jarvis_prewarmed"] is True


def test_realtime_model_uses_locked_streaming_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Speech-to-speech runs with the locked voice and no separate TTS stage."""
    use_test_google_key(monkeypatch)
    model = build_realtime_model()
    options = model._opts

    assert isinstance(model, google_realtime.RealtimeModel)
    assert options.model == REALTIME_MODEL == "gemini-3.8-live"
    assert options.voice == REALTIME_VOICE == "Charon"
    assert options.response_modalities == REALTIME_MODALITIES == ["AUDIO"]
    assert options.api_version == REALTIME_API_VERSION == "v1beta"
    assert options.proactivity is True
    assert options.tool_behavior == google_types.Behavior.BLOCKING
    assert options.conn_options.max_retry == 3
    assert options.conn_options.retry_interval == 2.0


def test_restart_recreates_the_locked_realtime_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recovery rebuild must not drift to a different model or voice."""
    use_test_google_key(monkeypatch)
    first = build_realtime_model()
    second = build_realtime_model()

    assert first is not second
    assert first._opts.model == second._opts.model == REALTIME_MODEL
    assert first._opts.voice == second._opts.voice == REALTIME_VOICE
    assert (
        first._opts.response_modalities
        == second._opts.response_modalities
        == REALTIME_MODALITIES
    )
    assert first._opts.api_version == second._opts.api_version == REALTIME_API_VERSION


async def test_realtime_session_accepts_low_latency_startup_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SDK must accept a realtime session with immediate audio streaming."""
    use_test_google_key(monkeypatch)
    session = AgentSession(
        llm=build_realtime_model(),
        aec_warmup_duration=3.0,
        min_consecutive_speech_delay=0.0,
        max_tool_steps=8,
    )

    assert isinstance(session, AgentSession)
    assert session._opts.min_consecutive_speech_delay == 0.0
    await session.aclose()


def test_room_options_survive_participant_reconnect() -> None:
    """A browser leave must not tear down the agent before the user returns."""
    options = build_room_options()

    assert options.close_on_disconnect is False
    assert options.delete_room_on_close is False
    assert options.audio_input is not None
    assert options.video_input is True


class _FakeRoomIO:
    """Minimal stand-in for RoomIO's participant linking surface."""

    def __init__(self, identity: str | None = None) -> None:
        self.linked = SimpleNamespace(identity=identity) if identity else None
        self.set_calls: list[str] = []
        self.unset_calls = 0

    @property
    def linked_participant(self):
        return self.linked

    def set_participant(self, identity: str) -> None:
        self.linked = SimpleNamespace(identity=identity)
        self.set_calls.append(identity)

    def unset_participant(self) -> None:
        self.linked = None
        self.unset_calls += 1


async def test_relink_uses_new_identity_after_browser_reconnect() -> None:
    """A fresh frontend identity must not be left attached to a stale RoomIO link."""
    fake_room_io = _FakeRoomIO("old-user")
    room = SimpleNamespace(remote_participants={"old-user": object()})
    shutdown_calls: list[bool] = []
    coordinator = ParticipantRelinkCoordinator(
        room=room,
        get_room_io=lambda: fake_room_io,
        shutdown=lambda: shutdown_calls.append(True),
        grace_seconds=0.01,
    )

    coordinator.on_participant_connected(SimpleNamespace(identity="old-user"))
    assert coordinator.linked_identity == "old-user"

    # RoomIO clears its future before our disconnect callback runs, so the coordinator
    # must rely on the identity it remembered, not on room_io.linked_participant.
    coordinator.on_participant_disconnected(SimpleNamespace(identity="old-user"))
    assert fake_room_io.unset_calls == 1
    assert coordinator.needs_relink is True

    fake_room_io.linked = None
    room.remote_participants = {"new-user": object()}
    coordinator.on_participant_connected(SimpleNamespace(identity="new-user"))
    assert fake_room_io.set_calls == ["new-user"]
    assert coordinator.linked_identity == "new-user"
    assert coordinator.needs_relink is False
    assert shutdown_calls == []

    coordinator.cancel_shutdown()
    await asyncio.sleep(0)


def test_force_link_rebuilds_even_when_identity_is_unchanged() -> None:
    """A rebuilt session needs a fresh microphone subscribe, not a no-op rename."""
    fake_room_io = _FakeRoomIO("same-user")
    room = SimpleNamespace(remote_participants={"same-user": object()})
    shutdown_calls: list[bool] = []
    coordinator = ParticipantRelinkCoordinator(
        room=room,
        get_room_io=lambda: fake_room_io,
        shutdown=lambda: shutdown_calls.append(True),
    )

    coordinator.force_link("same-user")

    assert fake_room_io.unset_calls == 1
    assert fake_room_io.set_calls == ["same-user"]
    assert coordinator.linked_identity == "same-user"
    assert shutdown_calls == []


def test_live_mic_requires_a_subscribed_unmuted_track() -> None:
    """A participant left in the room after stream close is not a live mic."""

    def participant(*, subscribed: bool, muted: bool, track: object | None):
        publication = SimpleNamespace(
            source=rtc.TrackSource.SOURCE_MICROPHONE,
            subscribed=subscribed,
            muted=muted,
            track=track,
        )
        return SimpleNamespace(track_publications={0: publication})

    assert participant_has_live_mic(
        participant(subscribed=True, muted=False, track=object())
    )
    assert not participant_has_live_mic(
        participant(subscribed=False, muted=False, track=object())
    )
    assert not participant_has_live_mic(
        participant(subscribed=True, muted=True, track=object())
    )
    assert not participant_has_live_mic(
        participant(subscribed=True, muted=False, track=None)
    )
