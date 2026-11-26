"""Deterministic tests for the sleep/wake and dead-mic recovery architecture.

No LiveKit cloud, no real audio, no real timing: fake clocks drive the
watchdog and sleep detector, fake rooms/sessions drive the supervisor.
"""

import asyncio
import logging
from types import SimpleNamespace

import pytest
from livekit import rtc
from livekit.agents import CloseReason

from recovery import (
    AudioFrameWatchdog,
    AudioPathRecovery,
    GreetingController,
    IdleSessionRecycler,
    ModelLivenessWatchdog,
    ReplyNudge,
    SessionSupervisor,
    SleepWakeDetector,
    WatchdogFrameProcessor,
)


class FakeClock:
    """Injectable monotonic + wall clock pair."""

    def __init__(self) -> None:
        self.mono = 1000.0
        self.wall = 1_700_000_000.0

    def monotonic(self) -> float:
        return self.mono

    def time(self) -> float:
        return self.wall

    def advance(self, seconds: float) -> None:
        self.mono += seconds
        self.wall += seconds

    def sleep_and_wake(self, seconds: float) -> None:
        """Wall clock leaps forward (NTP on wake); monotonic barely moves."""
        self.mono += 2.0
        self.wall += seconds


def make_frame() -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=bytes(320), sample_rate=16000, num_channels=1, samples_per_channel=160
    )


def make_speech_frame() -> rtc.AudioFrame:
    """A loud 10 ms frame, used to prove the user actually spoke."""
    return rtc.AudioFrame(
        data=b"\x00\x40" * 160,
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=160,
    )


def make_quiet_speech_frame() -> rtc.AudioFrame:
    """A 0.003 peak frame: the level the browser mic actually produced."""
    return rtc.AudioFrame(
        data=b"\x62\x00" * 160,
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=160,
    )


def make_noise_frame() -> rtc.AudioFrame:
    """A 0.0005 peak frame: below the real-speech threshold."""
    return rtc.AudioFrame(
        data=b"\x10\x00" * 160,
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=160,
    )


class FakeRoomIO:
    def __init__(self, identity: str | None = "user") -> None:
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


def make_room(muted: bool = False, subscribed: bool = True) -> SimpleNamespace:
    publication = SimpleNamespace(
        source=rtc.TrackSource.SOURCE_MICROPHONE,
        subscribed=subscribed,
        muted=muted,
        track=object(),
    )
    participant = SimpleNamespace(
        identity="user", track_publications={"mic": publication}
    )
    return SimpleNamespace(remote_participants={"user": participant})


def make_watchdog(clock, room=None, room_io=None, processor=None):
    notifications: list[str] = []
    escalations: list[str] = []

    async def notify(kind: str) -> None:
        notifications.append(kind)

    async def escalate(reason: str) -> None:
        escalations.append(reason)

    watchdog = AudioFrameWatchdog(
        room=room if room is not None else make_room(),
        get_room_io=lambda: room_io if room_io is not None else FakeRoomIO(),
        processor=processor
        if processor is not None
        else WatchdogFrameProcessor(monotonic=clock.monotonic),
        notify_frontend=notify,
        on_escalate=escalate,
        monotonic=clock.monotonic,
        # Tests use short timings; production defaults are deliberately longer
        # so a normal frame gap can never tear down a healthy session.
        stall_timeout=3.0,
        consecutive_stalls=1,
        backoff_base=1.0,
        escalation_cooldown=0.0,
    )
    return watchdog, notifications, escalations


# --- WatchdogFrameProcessor -------------------------------------------------


def test_processor_records_frames_and_delegates() -> None:
    clock = FakeClock()
    seen = []

    class Inner:
        enabled = True

        def _process(self, frame):
            seen.append(frame)
            return frame

        def _close(self):
            seen.append("closed")

    processor = WatchdogFrameProcessor(Inner(), monotonic=clock.monotonic)
    assert processor.last_frame_at is None

    frame = make_frame()
    clock.advance(1.5)
    assert processor._process(frame) is frame
    assert processor.last_frame_at == clock.mono
    assert processor.frame_count == 1
    assert seen == [frame]

    # A session close must not destroy the shared native enhancer: doing that
    # on the event loop stalls audio and forces a costly re-init each restart.
    processor._close()
    assert processor.last_frame_at is None
    assert seen == [frame]

    # It is released only once, when the job actually ends.
    processor.close_inner()
    assert seen[-1] == "closed"


def test_processor_fails_open_on_inner_error() -> None:
    class Broken:
        enabled = True

        def _process(self, frame):
            raise RuntimeError("enhancer exploded")

        def _close(self):
            pass

    processor = WatchdogFrameProcessor(Broken())
    frame = make_frame()
    assert processor._process(frame) is frame


def test_processor_bypasses_an_enhancer_that_silences_speech(caplog) -> None:
    """A broken enhancer must never be able to make the model deaf."""

    class SilencingEnhancer:
        def __init__(self) -> None:
            self.enabled = True

        def _process(self, frame):
            # A brand-new frame, as ai-coustics returns on success, but silent.
            return rtc.AudioFrame(
                data=bytes(320),
                sample_rate=frame.sample_rate,
                num_channels=frame.num_channels,
                samples_per_channel=frame.samples_per_channel,
            )

        def _close(self) -> None:
            pass

    inner = SilencingEnhancer()
    processor = WatchdogFrameProcessor(inner)
    assert processor.enhancer_bypassed is False

    with caplog.at_level(logging.DEBUG, logger="jarvis.recovery"):
        for _ in range(processor._ENHANCER_SILENCE_FRAMES + 1):
            processor._process(make_speech_frame())

    assert processor.enhancer_bypassed is True
    assert inner.enabled is False
    # The wrapper stays enabled so watchdog observation continues.
    assert processor.enabled is True
    # A handled recovery is a warning, not a new fatal error for the user.
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)


def test_processor_retries_a_bypassed_enhancer_after_long_silence() -> None:
    """A temporary enhancer glitch must not disable enhancement forever."""
    clock = FakeClock()

    class RecoveringEnhancer:
        def __init__(self) -> None:
            self.enabled = True
            self.broken = True

        def _process(self, frame):
            if not self.broken:
                return frame
            return rtc.AudioFrame(
                data=bytes(320),
                sample_rate=frame.sample_rate,
                num_channels=frame.num_channels,
                samples_per_channel=frame.samples_per_channel,
            )

        def _close(self) -> None:
            pass

    inner = RecoveringEnhancer()
    processor = WatchdogFrameProcessor(inner, monotonic=clock.monotonic)
    for _ in range(processor._ENHANCER_SILENCE_FRAMES + 1):
        processor._process(make_speech_frame())
    assert processor.enhancer_bypassed is True

    inner.broken = False
    clock.advance(processor._ENHANCER_RETRY_AFTER + 1.0)
    processor._process(make_frame())  # silence triggers the quiet-period retry
    assert processor.enhancer_bypassed is False
    assert inner.enabled is True

    processor._process(make_speech_frame())
    assert processor.enhancer_bypassed is False


def test_quiet_browser_speech_is_detected_and_bypasses_silent_enhancer() -> None:
    """The frontend mic speaks at ~0.003 peak, not the old 0.01 threshold."""
    clock = FakeClock()

    class SilencingEnhancer:
        enabled = True

        def _process(self, frame):
            return rtc.AudioFrame(
                data=bytes(320),
                sample_rate=frame.sample_rate,
                num_channels=frame.num_channels,
                samples_per_channel=frame.samples_per_channel,
            )

        def _close(self) -> None:
            pass

    processor = WatchdogFrameProcessor(SilencingEnhancer(), monotonic=clock.monotonic)
    for _ in range(processor._ENHANCER_SILENCE_FRAMES + 1):
        processor._process(make_quiet_speech_frame())

    assert processor.last_speech_at is not None
    assert processor.enhancer_bypassed is True


def test_noise_floor_is_not_counted_as_speech() -> None:
    """Lowering the threshold must not arm liveness on room noise."""
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    for _ in range(processor._ENHANCER_SILENCE_FRAMES + 1):
        processor._process(make_noise_frame())

    assert processor.last_speech_at is None
    assert processor.enhancer_bypassed is False


def test_processor_does_not_retry_enhancer_during_speech() -> None:
    clock = FakeClock()

    class SilencingEnhancer:
        enabled = True

        def _process(self, frame):
            return rtc.AudioFrame(
                data=bytes(320),
                sample_rate=frame.sample_rate,
                num_channels=frame.num_channels,
                samples_per_channel=frame.samples_per_channel,
            )

        def _close(self) -> None:
            pass

    inner = SilencingEnhancer()
    processor = WatchdogFrameProcessor(inner, monotonic=clock.monotonic)
    for _ in range(processor._ENHANCER_SILENCE_FRAMES + 1):
        processor._process(make_speech_frame())
    assert processor.enhancer_bypassed is True

    clock.advance(processor._ENHANCER_RETRY_AFTER + 1.0)
    processor._process(make_speech_frame())
    assert processor.enhancer_bypassed is True
    assert inner.enabled is False


def test_failed_enhancer_probe_rebypasses_within_a_word() -> None:
    """A retry must not silence a whole utterance before giving up."""
    clock = FakeClock()

    class SilencingEnhancer:
        enabled = True

        def _process(self, frame):
            return rtc.AudioFrame(
                data=bytes(320),
                sample_rate=frame.sample_rate,
                num_channels=frame.num_channels,
                samples_per_channel=frame.samples_per_channel,
            )

        def _close(self) -> None:
            pass

    processor = WatchdogFrameProcessor(SilencingEnhancer(), monotonic=clock.monotonic)
    for _ in range(processor._ENHANCER_SILENCE_FRAMES + 1):
        processor._process(make_speech_frame())
    assert processor.enhancer_bypassed is True

    clock.advance(processor._ENHANCER_RETRY_AFTER + 1.0)
    processor.retry_enhancer()
    processor._process(make_speech_frame())
    assert processor.enhancer_bypassed is False
    processor._process(make_speech_frame())
    assert processor.enhancer_bypassed is True


def test_retry_enhancer_is_explicit_on_reconnect() -> None:
    class SilencingEnhancer:
        enabled = True

        def _process(self, frame):
            return frame

        def _close(self) -> None:
            pass

    inner = SilencingEnhancer()
    processor = WatchdogFrameProcessor(inner)
    processor.bypass_enhancer()
    assert processor.enhancer_bypassed is True
    assert inner.enabled is False

    processor.retry_enhancer()
    assert processor.enhancer_bypassed is False
    assert inner.enabled is True


def test_processor_does_not_bypass_on_normal_enhancement() -> None:
    class GoodEnhancer:
        enabled = True

        def _process(self, frame):
            return frame

    processor = WatchdogFrameProcessor(GoodEnhancer())
    for _ in range(processor._ENHANCER_SILENCE_FRAMES + 5):
        processor._process(make_speech_frame())
    assert processor.enhancer_bypassed is False


async def test_recent_stream_close_is_not_a_dead_mic() -> None:
    """RoomIO closes the processor while rebinding; that is not a stalled mic."""
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    processor._process(make_frame())
    clock.advance(3.1)
    processor._close()
    assert processor.recently_closed() is True

    watchdog, notifications, escalations = make_watchdog(
        clock, room_io=FakeRoomIO(), processor=processor
    )
    assert await watchdog.tick() is None
    assert notifications == []
    assert escalations == []


# --- AudioFrameWatchdog -----------------------------------------------------


async def test_watchdog_disarmed_without_participant() -> None:
    clock = FakeClock()
    watchdog, notifications, escalations = make_watchdog(
        clock, room_io=FakeRoomIO(identity=None)
    )
    clock.advance(60)
    assert await watchdog.tick() is None
    assert notifications == []
    assert escalations == []


async def test_watchdog_healthy_frames_take_no_action() -> None:
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    watchdog, _, escalations = make_watchdog(clock, processor=processor)
    await watchdog.tick()  # arm
    for _ in range(10):
        clock.advance(1)
        processor._process(make_frame())
        assert await watchdog.tick() is None
    assert escalations == []


async def test_watchdog_escalation_ladder_with_backoff() -> None:
    clock = FakeClock()
    room_io = FakeRoomIO()
    watchdog, notifications, escalations = make_watchdog(clock, room_io=room_io)

    await watchdog.tick()  # arm; no frames ever arrive
    clock.advance(3.1)  # past stall_timeout

    # Attempt 1: the non-destructive step first - ask the frontend to verify.
    assert await watchdog.tick() == "notify"
    assert notifications == ["mic_check"]
    assert room_io.unset_calls == 0

    # Backoff: an immediate second tick does nothing.
    assert await watchdog.tick() is None

    # Attempt 2 after 1s backoff: rebuild the RoomIO input stream.
    clock.advance(1.0)
    assert await watchdog.tick() == "rebind"
    assert room_io.unset_calls == 1
    assert room_io.set_calls == ["user"]

    # Attempt 3 after 2s backoff, plus the stream-restart guard: escalate.
    clock.advance(3.0)
    assert await watchdog.tick() == "escalate"
    assert escalations == ["audio-stall"]

    # Attempt 4 after 4s backoff: ladder cycles back to notify.
    clock.advance(4.0)
    assert await watchdog.tick() == "notify"
    assert notifications == ["mic_check", "mic_check"]


async def test_watchdog_muted_track_never_triggers() -> None:
    clock = FakeClock()
    watchdog, notifications, escalations = make_watchdog(
        clock, room=make_room(muted=True)
    )
    clock.advance(60)
    assert await watchdog.tick() is None
    assert notifications == []
    assert escalations == []


async def test_watchdog_unsubscribed_track_never_triggers() -> None:
    clock = FakeClock()
    watchdog, _, escalations = make_watchdog(clock, room=make_room(subscribed=False))
    clock.advance(60)
    assert await watchdog.tick() is None
    assert escalations == []


async def test_watchdog_resets_after_recovery() -> None:
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    room_io = FakeRoomIO()
    watchdog, _, _ = make_watchdog(clock, room_io=room_io, processor=processor)

    await watchdog.tick()
    clock.advance(3.1)
    assert await watchdog.tick() == "notify"

    # Frames flow again: healthy log + full reset.
    clock.advance(0.5)
    processor._process(make_frame())
    assert await watchdog.tick() is None

    # A later stall starts the ladder from the beginning (non-destructive
    # frontend check first), with no accumulation from the earlier stall.
    clock.advance(3.1)
    assert await watchdog.tick() == "notify"
    assert room_io.unset_calls == 0


# --- SleepWakeDetector ------------------------------------------------------


async def test_sleep_detector_ignores_normal_ticks() -> None:
    clock = FakeClock()
    wakes: list[float] = []

    async def on_wake(gap: float) -> None:
        wakes.append(gap)

    detector = SleepWakeDetector(on_wake, monotonic=clock.monotonic, wall=clock.time)
    for _ in range(5):
        clock.advance(2.0)
        assert await detector.tick() is None
    assert wakes == []


async def test_sleep_detector_detects_wall_clock_jump() -> None:
    clock = FakeClock()
    wakes: list[float] = []

    async def on_wake(gap: float) -> None:
        wakes.append(gap)

    detector = SleepWakeDetector(on_wake, monotonic=clock.monotonic, wall=clock.time)
    clock.advance(2.0)
    await detector.tick()

    clock.sleep_and_wake(3600.0)  # one hour of sleep
    gap = await detector.tick()
    assert gap is not None and gap > 3500
    assert len(wakes) == 1

    # The next normal tick must not fire again.
    clock.advance(2.0)
    assert await detector.tick() is None
    assert len(wakes) == 1


async def test_sleep_detector_ignores_delayed_heartbeat() -> None:
    """A frozen event loop is NOT sleep and must never restart a live session.

    Browser tools and SSL setup on Windows can block this agent's loop for
    seconds. Treating that gap as wake is what rebuilt healthy sessions
    mid-conversation.
    """
    clock = FakeClock()
    wakes: list[float] = []

    async def on_wake(gap: float) -> None:
        wakes.append(gap)

    detector = SleepWakeDetector(on_wake, monotonic=clock.monotonic, wall=clock.time)
    clock.advance(60.0)  # the 2s heartbeat did not run for a minute
    assert await detector.tick() is None
    assert wakes == []


async def test_sleep_detector_respects_wake_cooldown() -> None:
    clock = FakeClock()
    wakes: list[float] = []

    async def on_wake(gap: float) -> None:
        wakes.append(gap)

    detector = SleepWakeDetector(on_wake, monotonic=clock.monotonic, wall=clock.time)
    clock.sleep_and_wake(3600.0)
    assert await detector.tick() is not None

    clock.sleep_and_wake(3600.0)
    assert await detector.tick() is None
    assert len(wakes) == 1

    clock.advance(121.0)
    clock.sleep_and_wake(3600.0)
    assert await detector.tick() is not None
    assert len(wakes) == 2


# --- IdleSessionRecycler ----------------------------------------------------


def make_idle_recycler(clock, *, has_participant=None, idle_after: float = 480.0):
    reasons: list[str] = []

    async def on_idle(reason: str) -> None:
        reasons.append(reason)

    recycler = IdleSessionRecycler(
        on_idle=on_idle,
        monotonic=clock.monotonic,
        has_participant=has_participant,
        idle_after=idle_after,
    )
    return recycler, reasons


async def test_idle_recycler_waits_for_the_idle_threshold() -> None:
    clock = FakeClock()
    recycler, reasons = make_idle_recycler(clock, has_participant=lambda: True)

    clock.advance(479.0)
    assert await recycler.tick() is None
    assert reasons == []

    clock.advance(1.0)
    assert await recycler.tick() == "idle-refresh"
    assert reasons == ["idle-refresh"]


async def test_idle_recycler_leaves_an_empty_room_alone() -> None:
    clock = FakeClock()
    present = SimpleNamespace(value=False)
    recycler, reasons = make_idle_recycler(clock, has_participant=lambda: present.value)

    clock.advance(3600.0)
    assert recycler.is_idle() is True
    assert await recycler.tick() is None
    assert reasons == []

    # The returning participant makes recycling safe again.
    present.value = True
    assert await recycler.tick() == "idle-refresh"
    assert reasons == ["idle-refresh"]


async def test_idle_recycler_rearms_after_user_activity() -> None:
    clock = FakeClock()
    recycler, reasons = make_idle_recycler(clock, has_participant=lambda: True)

    clock.advance(400.0)
    recycler.note_activity()
    clock.advance(400.0)
    assert await recycler.tick() is None
    assert reasons == []

    clock.advance(80.0)
    assert await recycler.tick() == "idle-refresh"
    # A refresh resets the timer; it cannot fire twice in one quiet stretch.
    assert await recycler.tick() is None
    assert reasons == ["idle-refresh"]


def test_idle_recycler_reports_a_stale_session_on_return() -> None:
    """A participant reconnect can decide to rebuild before speech arrives."""
    clock = FakeClock()
    recycler, _ = make_idle_recycler(clock)

    clock.advance(3600.0)
    assert recycler.is_idle() is True

    # The reconnect handler resets the timer as soon as the participant returns.
    recycler.reset()
    assert recycler.is_idle() is False


# --- SessionSupervisor ------------------------------------------------------


class FakeSession:
    def __init__(self, name: str) -> None:
        self.name = name
        self.handlers: dict[str, list] = {}
        self.history = SimpleNamespace(items=[f"history-of-{name}"])
        self.closed = False

    def on(self, event: str, callback) -> None:
        self.handlers.setdefault(event, []).append(callback)

    def emit(self, event: str, ev) -> None:
        for callback in list(self.handlers.get(event, [])):
            callback(ev)

    async def aclose(self) -> None:
        self.closed = True


def make_supervisor(**kwargs):
    created: list[FakeSession] = []
    contexts: list = []

    async def start_session(chat_ctx):
        contexts.append(chat_ctx)
        session = FakeSession(f"s{len(created)}")
        created.append(session)
        return session

    supervisor = SessionSupervisor(start_session, **kwargs)
    return supervisor, created, contexts


async def drain(supervisor: SessionSupervisor) -> None:
    while supervisor._tasks:
        await asyncio.gather(*list(supervisor._tasks))


async def test_supervisor_restarts_on_unrecoverable_error() -> None:
    supervisor, created, contexts = make_supervisor()
    first = await supervisor.initialize()

    first.emit("error", SimpleNamespace(error=SimpleNamespace(recoverable=False)))
    await drain(supervisor)

    assert first.closed is True
    assert len(created) == 2
    assert supervisor.session is created[1]
    # The conversation history is carried into the new session.
    assert contexts == [None, first.history]


async def test_supervisor_trims_history_before_restart() -> None:
    """A rejected oversized context must not be replayed into the new session."""
    supervisor, created, contexts = make_supervisor(history_limit=2)
    first = await supervisor.initialize()

    truncations: list[int] = []

    class History:
        def truncate(self, *, max_items: int):
            truncations.append(max_items)
            return self

    first.history = History()
    first.emit("error", SimpleNamespace(error=SimpleNamespace(recoverable=False)))
    await drain(supervisor)

    assert truncations == [2]
    assert contexts[1] is first.history
    assert len(created) == 2


async def test_supervisor_ignores_recoverable_errors() -> None:
    supervisor, created, _ = make_supervisor()
    first = await supervisor.initialize()

    first.emit("error", SimpleNamespace(error=SimpleNamespace(recoverable=True)))
    await drain(supervisor)

    assert len(created) == 1
    assert first.closed is False


async def test_supervisor_stops_restarting_on_provider_quota_exhaustion() -> None:
    """A credit/quota 429 cannot be fixed by rebuilding the session."""
    supervisor, created, _ = make_supervisor()
    first = await supervisor.initialize()

    quota_error = SimpleNamespace(
        recoverable=False,
        error=SimpleNamespace(
            error=RuntimeError(
                "429 Too Many Requests: Realtime (sts) credit quota exhausted. "
                "Wait for the next billing cycle or upgrade your plan. "
                "(category: MaxGatewayCredits)"
            )
        ),
    )
    first.emit("error", SimpleNamespace(error=quota_error))
    await drain(supervisor)

    assert len(created) == 1
    assert supervisor.session is first
    assert first.closed is False
    assert await supervisor.recover("late-trigger") is False
    assert len(created) == 1


async def test_supervisor_stops_restarting_on_openai_quota_error() -> None:
    """OpenAI billing errors are permanent too, even without the word credit."""
    supervisor, created, _ = make_supervisor()
    first = await supervisor.initialize()

    quota_error = SimpleNamespace(
        recoverable=False,
        error=RuntimeError(
            "Error code: insufficient_quota - You exceeded your current quota, "
            "please check your plan and billing details."
        ),
    )
    first.emit("error", SimpleNamespace(error=quota_error))
    await drain(supervisor)

    assert len(created) == 1
    assert supervisor.session is first
    assert await supervisor.recover("late-trigger") is False
    assert len(created) == 1


async def test_supervisor_stops_restarting_on_openai_credit_balance_exhausted() -> None:
    """The exact Realtime API no-credits error is permanent."""
    supervisor, created, _ = make_supervisor()
    first = await supervisor.initialize()

    quota_error = SimpleNamespace(
        recoverable=False,
        error=RuntimeError(
            "OpenAI Realtime API returned an error: You have no credits remaining. "
            "Add credits to continue using the API. "
            "type='insufficient_quota', code='credit_balance_exhausted'"
        ),
    )
    first.emit("error", SimpleNamespace(error=quota_error))
    await drain(supervisor)

    assert len(created) == 1
    assert supervisor.session is first
    assert await supervisor.recover("late-trigger") is False
    assert len(created) == 1


async def test_supervisor_stops_restarting_on_invalid_api_key() -> None:
    """A bad provider key is permanent; restarts only burn time and credits."""
    supervisor, created, _ = make_supervisor()
    first = await supervisor.initialize()

    auth_error = SimpleNamespace(
        recoverable=False,
        error=RuntimeError(
            "OpenAI Realtime API returned an error: Incorrect API key provided. "
            "code='invalid_api_key'"
        ),
    )
    first.emit("error", SimpleNamespace(error=auth_error))
    await drain(supervisor)

    assert len(created) == 1
    assert supervisor.session is first
    assert await supervisor.recover("late-trigger") is False
    assert len(created) == 1


async def test_supervisor_stops_restarting_on_google_api_key_error() -> None:
    """A rejected Gemini API key is permanent too."""
    supervisor, created, _ = make_supervisor()
    first = await supervisor.initialize()

    auth_error = SimpleNamespace(
        recoverable=False,
        error=RuntimeError(
            "Gemini Realtime API error: API key not valid. Please pass a valid "
            "API key. reason='API_KEY_INVALID'"
        ),
    )
    first.emit("error", SimpleNamespace(error=auth_error))
    await drain(supervisor)

    assert len(created) == 1
    assert supervisor.session is first
    assert await supervisor.recover("late-trigger") is False
    assert len(created) == 1


async def test_supervisor_restarts_on_error_close_only() -> None:
    supervisor, created, _ = make_supervisor()
    first = await supervisor.initialize()

    first.emit("close", SimpleNamespace(reason=CloseReason.USER_INITIATED))
    await drain(supervisor)
    assert len(created) == 1

    first.emit("close", SimpleNamespace(reason=CloseReason.ERROR))
    await drain(supervisor)
    assert len(created) == 2
    assert first.closed is True


async def test_supervisor_ignores_events_from_old_sessions() -> None:
    supervisor, created, _ = make_supervisor()
    first = await supervisor.initialize()
    await supervisor.recover("sleep/wake")
    assert len(created) == 2

    # The superseded session emits a late error while closing: no double restart.
    first.emit("error", SimpleNamespace(error=SimpleNamespace(recoverable=False)))
    first.emit("close", SimpleNamespace(reason=CloseReason.ERROR))
    await drain(supervisor)
    assert len(created) == 2


async def test_supervisor_coalesces_concurrent_triggers() -> None:
    gate = asyncio.Event()
    created: list[FakeSession] = []

    async def start_session(chat_ctx):
        if created:  # block the restart, not the initial start
            await gate.wait()
        session = FakeSession(f"s{len(created)}")
        created.append(session)
        return session

    supervisor = SessionSupervisor(start_session)
    await supervisor.initialize()

    first = asyncio.create_task(supervisor.recover("sleep/wake"))
    await asyncio.sleep(0)  # let the first recovery take the lock
    second = await supervisor.recover("audio-stall")
    assert second is False  # coalesced, not queued

    gate.set()
    assert await first is True
    assert len(created) == 2  # exactly one rebuild


async def test_supervisor_circuit_breaker() -> None:
    clock = FakeClock()
    supervisor, created, _ = make_supervisor(max_restarts=2, monotonic=clock.monotonic)
    await supervisor.initialize()

    assert await supervisor.recover("wake-1") is True
    assert await supervisor.recover("wake-2") is True
    assert await supervisor.recover("wake-3") is False
    assert len(created) == 3  # initial + 2 restarts, third blocked

    # After the window passes, recovery is allowed again.
    clock.advance(601)
    assert await supervisor.recover("wake-4") is True
    assert len(created) == 4


async def test_supervisor_retries_failed_start() -> None:
    attempts = []
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def start_session(chat_ctx):
        attempts.append(chat_ctx)
        if len(attempts) == 2:  # first restart attempt fails
            raise RuntimeError("network still down")
        return FakeSession(f"s{len(attempts)}")

    supervisor = SessionSupervisor(start_session, sleep=fake_sleep)
    await supervisor.initialize()

    assert await supervisor.recover("sleep/wake") is True
    assert len(attempts) == 3  # initial + failed restart + successful restart
    assert sleeps == [2.0]
    assert supervisor.session is not None


async def test_supervisor_on_restarted_hook() -> None:
    reasons: list[str] = []

    async def on_restarted(reason: str) -> None:
        reasons.append(reason)

    supervisor, _, _ = make_supervisor(on_restarted=on_restarted)
    await supervisor.initialize()
    await supervisor.recover("sleep/wake")
    assert reasons == ["sleep/wake"]


async def test_supervisor_aclose_prevents_further_restarts() -> None:
    supervisor, created, _ = make_supervisor()
    first = await supervisor.initialize()
    await supervisor.aclose()
    assert first.closed is True
    assert await supervisor.recover("late-trigger") is False
    assert len(created) == 1


# --- ModelLivenessWatchdog --------------------------------------------------


def make_liveness(clock, processor, *, with_audio: bool = False, has_live_mic=None):
    stalled: list[str] = []
    audio_stalled: list[str] = []

    async def on_stalled(reason: str) -> None:
        stalled.append(reason)

    async def on_audio_stalled(reason: str) -> None:
        audio_stalled.append(reason)

    watchdog = ModelLivenessWatchdog(
        processor=processor,
        on_stalled=on_stalled,
        on_audio_stalled=on_audio_stalled if with_audio else None,
        has_live_mic=has_live_mic,
        monotonic=clock.monotonic,
        interval=1.0,
        speech_window=30.0,
        no_activity_timeout=25.0,
        cooldown=90.0,
    )
    return watchdog, stalled, audio_stalled


async def test_model_liveness_ignores_silence() -> None:
    """A quiet room is healthy; only speech-without-response is suspicious."""
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    liveness, stalled, audio_stalled = make_liveness(clock, processor)

    clock.advance(120.0)
    assert await liveness.tick() is None
    assert stalled == []
    assert audio_stalled == []


async def test_model_liveness_detects_dead_provider_after_speech() -> None:
    """No provider events at all means the pipeline session must be rebuilt."""
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    liveness, stalled, _ = make_liveness(clock, processor)

    processor._process(make_speech_frame())
    clock.advance(26.0)
    assert await liveness.tick() == "provider-stalled"
    assert stalled == ["provider-stalled"]

    # Cooldown prevents a repeat restart while the new session connects.
    clock.advance(5.0)
    assert await liveness.tick() is None
    assert stalled == ["provider-stalled"]


async def test_model_liveness_waits_for_a_long_browser_tool() -> None:
    """A slow tool is not a dead model: do not restart mid-task."""
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    liveness, stalled, _ = make_liveness(clock, processor)

    processor._process(make_speech_frame())
    liveness.tool_started()
    clock.advance(60.0)
    assert await liveness.tick() is None
    assert stalled == []

    liveness.tool_ended()
    processor._process(make_speech_frame())
    clock.advance(26.0)
    assert await liveness.tick() == "provider-stalled"
    assert stalled == ["provider-stalled"]


async def test_model_liveness_activity_resets_the_timer() -> None:
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    liveness, stalled, _ = make_liveness(clock, processor)

    processor._process(make_speech_frame())
    clock.advance(20.0)
    liveness.note_activity()
    clock.advance(10.0)
    assert await liveness.tick() is None
    assert stalled == []


async def test_model_liveness_hold_covers_a_slow_opening_greeting() -> None:
    """A generate_reply timeout must not trigger a whole session restart."""
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    liveness, stalled, audio_stalled = make_liveness(clock, processor, with_audio=True)

    processor._process(make_speech_frame())
    liveness.hold()
    clock.advance(60.0)
    assert await liveness.tick() is None
    assert stalled == []
    assert audio_stalled == []

    liveness.release()
    processor._process(make_speech_frame())
    clock.advance(26.0)
    assert await liveness.tick() == "provider-stalled"
    assert stalled == ["provider-stalled"]


class _GreetingHandle:
    def __init__(self, error: Exception | None) -> None:
        self._error = error
        self.interrupts = 0

    async def wait_for_playout(self) -> None:
        return None

    def interrupt(self, *, force: bool = False) -> None:
        self.interrupts += 1

    def exception(self) -> Exception | None:
        return self._error


class _HangingGreetingHandle(_GreetingHandle):
    def __init__(self) -> None:
        super().__init__(None)
        self._released = asyncio.Event()

    async def wait_for_playout(self) -> None:
        await self._released.wait()

    def interrupt(self, *, force: bool = False) -> None:
        super().interrupt(force=force)
        self._released.set()


class _GreetingSession:
    def __init__(self, *errors: Exception | None, hang_first: bool = False) -> None:
        self._errors = list(errors)
        self._hang_first = hang_first
        self.calls: list[str] = []
        self.handles: list[_GreetingHandle] = []

    def generate_reply(self, *, instructions: str):
        self.calls.append(instructions)
        error = self._errors.pop(0) if self._errors else None
        if self._hang_first and not self.handles:
            handle: _GreetingHandle = _HangingGreetingHandle()
        else:
            handle = _GreetingHandle(error)
        self.handles.append(handle)
        return handle


async def test_model_liveness_ignores_stale_speech_after_participant_leaves() -> None:
    """A browser disconnect must not be misread as a dead pipeline session."""
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    live = SimpleNamespace(value=False)
    liveness, stalled, audio_stalled = make_liveness(
        clock, processor, with_audio=True, has_live_mic=lambda: live.value
    )

    processor._process(make_speech_frame())
    clock.advance(40.0)
    assert await liveness.tick() is None
    assert stalled == []
    assert audio_stalled == []

    # When the participant returns, the reconnect handler resets the watchdog.
    live.value = True
    liveness.reset()
    processor._process(make_speech_frame())
    clock.advance(26.0)
    assert await liveness.tick() == "provider-stalled"
    assert stalled == ["provider-stalled"]


async def test_greeting_retries_a_transient_generation_timeout() -> None:
    """A slow opening reply is retried instead of restarting the session."""
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    liveness, _, _ = make_liveness(clock, processor)
    session = _GreetingSession(
        RuntimeError("generate_reply timed out"),
        RuntimeError("generate_reply timed out"),
        None,
    )
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    greeting = GreetingController(liveness, instructions="Hello", sleep=fake_sleep)

    assert await greeting.deliver(lambda: session) is True
    assert len(session.calls) == 3
    assert sleeps == [2.0, 4.0]
    assert greeting.pending is False
    assert liveness._hold_count == 0


async def test_greeting_retries_when_a_generation_never_produces_audio() -> None:
    """A dropped Gemini generation must not hold the room until frontend timeout."""
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    liveness, _, _ = make_liveness(clock, processor)
    session = _GreetingSession(None, hang_first=True)
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    greeting = GreetingController(
        liveness,
        instructions="Hello",
        attempt_timeout=0.01,
        sleep=fake_sleep,
    )

    assert await greeting.deliver(lambda: session) is True
    assert session.calls == ["Hello", "Hello"]
    assert session.handles[0].interrupts == 1
    assert sleeps == [2.0]
    assert greeting.pending is False
    assert liveness._hold_count == 0


async def test_greeting_stops_once_the_user_has_been_heard() -> None:
    """Heard speech after a restart must not trigger a duplicate greeting."""
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    liveness, _, _ = make_liveness(clock, processor)
    session = _GreetingSession(None)
    greeting = GreetingController(liveness, instructions="Hello")

    greeting.mark_heard()

    assert await greeting.deliver(lambda: session) is False
    assert session.calls == []


class _NudgeSession:
    def __init__(self, current_speech: object | None = None) -> None:
        self.current_speech = current_speech
        self.calls: list[str] = []

    def generate_reply(self, *, instructions: str):
        self.calls.append(instructions)
        return _GreetingHandle(None)


async def test_reply_nudge_answers_a_turn_that_produced_no_generation() -> None:
    """A heard-but-silent user turn gets one explicit reply request."""

    async def instant_sleep(_seconds: float) -> None:
        return None

    session = _NudgeSession()
    nudge = ReplyNudge(delay=8.0, sleep=instant_sleep)

    await nudge._run(0, lambda: session)

    assert session.calls == ["Respond now to the user's last message."]


async def test_reply_nudge_does_not_talk_over_an_active_reply() -> None:
    """A slow reply already in progress must not be duplicated."""

    async def instant_sleep(_seconds: float) -> None:
        return None

    session = _NudgeSession(current_speech=object())
    nudge = ReplyNudge(delay=8.0, sleep=instant_sleep)

    await nudge._run(0, lambda: session)

    assert session.calls == []


async def test_reply_nudge_is_cancelled_by_new_agent_activity() -> None:
    """Agent speech or a tool result invalidates an older pending nudge."""

    async def instant_sleep(_seconds: float) -> None:
        return None

    session = _NudgeSession()
    nudge = ReplyNudge(delay=8.0, sleep=instant_sleep)
    nudge.cancel()

    await nudge._run(0, lambda: session)

    assert session.calls == []


async def test_model_liveness_detects_audio_path_stall_with_live_provider() -> None:
    """Providers alive, but the model heard no recent speech: repair audio first."""
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    liveness, stalled, audio_stalled = make_liveness(clock, processor, with_audio=True)

    processor._process(make_speech_frame())
    clock.advance(5.0)
    liveness.note_activity()  # metrics/state events: the provider is alive
    clock.advance(21.0)

    assert await liveness.tick() == "audio-path-stalled"
    assert audio_stalled == ["audio-path-stalled"]
    assert stalled == []

    # Cooldown gives the rebind/bypass time to work.
    clock.advance(5.0)
    assert await liveness.tick() is None
    assert audio_stalled == ["audio-path-stalled"]


async def test_model_liveness_heard_audio_clears_audio_path_stall() -> None:
    """A provider speech-start is enough for realtime models without STT."""
    clock = FakeClock()
    processor = WatchdogFrameProcessor(monotonic=clock.monotonic)
    liveness, _, audio_stalled = make_liveness(clock, processor, with_audio=True)

    processor._process(make_speech_frame())
    clock.advance(20.0)
    liveness.note_activity()
    liveness.note_audio_heard()  # the realtime model saw the user speak
    clock.advance(10.0)
    assert await liveness.tick() is None
    assert audio_stalled == []


# --- AudioPathRecovery ------------------------------------------------------


def make_audio_path_recovery(clock, processor, room_io, *, room=None):
    restarts: list[str] = []

    async def on_restart(reason: str) -> None:
        restarts.append(reason)

    recovery = AudioPathRecovery(
        room=room if room is not None else make_room(),
        get_room_io=lambda: room_io,
        processor=processor,
        on_restart=on_restart,
        monotonic=clock.monotonic,
        cooldown=30.0,
    )
    return recovery, restarts


async def test_audio_path_recovery_ladder_restarts_last() -> None:
    clock = FakeClock()
    room_io = FakeRoomIO()

    class Enhancer:
        enabled = True

    processor = WatchdogFrameProcessor(Enhancer(), monotonic=clock.monotonic)
    recovery, restarts = make_audio_path_recovery(clock, processor, room_io)

    assert await recovery.recover() == "bypass"
    assert processor.enhancer_bypassed is True
    assert restarts == []

    clock.advance(30.0)
    assert await recovery.recover() == "rebind"
    assert room_io.unset_calls == 1
    assert room_io.set_calls == ["user"]
    assert restarts == []

    clock.advance(30.0)
    assert await recovery.recover() == "rebind"
    assert room_io.unset_calls == 2
    assert room_io.set_calls == ["user", "user"]
    assert restarts == []

    # Only after both cheap repairs fail does the session get rebuilt.
    clock.advance(30.0)
    assert await recovery.recover() == "restart"
    assert restarts == ["audio-path-stalled"]

    # Backoff prevents a restart loop.
    assert await recovery.recover() is None
    assert restarts == ["audio-path-stalled"]


async def test_audio_path_recovery_respects_a_deliberate_mute() -> None:
    """A muted user is left muted; recovery must not rebind or restart them."""
    clock = FakeClock()
    room_io = FakeRoomIO()

    class Enhancer:
        enabled = True

    processor = WatchdogFrameProcessor(Enhancer(), monotonic=clock.monotonic)
    recovery, restarts = make_audio_path_recovery(
        clock, processor, room_io, room=make_room(muted=True)
    )

    assert await recovery.recover() is None
    assert processor.enhancer_bypassed is False
    assert room_io.unset_calls == 0
    assert room_io.set_calls == []
    assert restarts == []


# --- Provider retry budget --------------------------------------------------


def test_realtime_model_has_bounded_retry_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The realtime socket retries briefly; liveness catches a dead provider."""
    from agent import build_realtime_model

    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    model = build_realtime_model()

    assert model._opts.conn_options.max_retry >= 3
    assert model._opts.conn_options.retry_interval >= 2.0
