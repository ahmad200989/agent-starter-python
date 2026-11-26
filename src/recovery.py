"""Self-healing audio and session recovery for Jarvis.

Seven cooperating components keep Jarvis able to hear the user across Windows
sleep/wake cycles, device changes, and provider connection drops:

- ``WatchdogFrameProcessor`` wraps the noise-cancellation processor and records
  frame arrivals and speech energy (the observation point for Layers 1 and 3).
- ``AudioFrameWatchdog`` detects a genuinely stalled input stream and escalates
  through notify -> rebind -> session restart (Layer 1).
- ``SleepWakeDetector`` compares monotonic and wall clocks to detect wake from
  sleep/standby (Layer 2). A merely delayed heartbeat is NOT sleep.
- ``ModelLivenessWatchdog`` checks end-to-end health: user speech is arriving,
  but the providers are producing nothing (Layer 3 observation point).
- ``SessionSupervisor`` owns the AgentSession lifecycle and rebuilds it exactly
  once per trigger, carrying history, without duplicate listeners or orphans.
- ``ReplyNudge`` asks the model to answer when a user turn was heard but no
  reply started, without talking over a reply or a tool call that is already
  in progress.
- ``IdleSessionRecycler`` refreshes provider sockets that have sat idle long
  enough to go stale, before the user returns and speaks to them.

All clocks are injectable so the recovery logic is tested deterministically
with fake clocks and fake rooms (Layer 4, see tests/test_recovery.py).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

from livekit import rtc
from livekit.agents import CloseReason, room_io

logger = logging.getLogger("jarvis.recovery")

# A float32 sample above this level is real microphone signal, not the noise
# floor. Used only to decide "the user is speaking", never to declare a mic dead.
# The browser mic probe measured normal speech at 0.002-0.010 peak; the old
# 0.01 threshold treated that speech as silence, so the enhancer could swallow
# it and the liveness watchdog never repaired the audio path.
SPEECH_RMS_THRESHOLD = 0.002


def participant_has_live_mic(participant: rtc.RemoteParticipant) -> bool:
    """True only when a subscribed, unmuted microphone track is still readable.

    A participant can remain in the room after its audio stream closes. Liveness
    checks must not keep treating old speech samples as evidence of a live input
    path in that state; otherwise a benign browser disconnect looks like a dead
    provider and triggers a pointless restart.
    """
    return any(
        publication.source == rtc.TrackSource.SOURCE_MICROPHONE
        and publication.subscribed
        and not publication.muted
        and publication.track is not None
        for publication in participant.track_publications.values()
    )


class WatchdogFrameProcessor(rtc.FrameProcessor[rtc.AudioFrame]):
    """Frame processor wrapper that records arrivals, energy, and stream closes.

    Delegates every call to the wrapped processor (ai-coustics), but compares
    raw input with enhanced output so an enhancer that silently drops speech can
    be bypassed automatically. Processing errors fail open: the original frame
    is returned so a broken enhancer can never make Jarvis deaf.

    ``enabled`` is independent of the inner processor on purpose. LiveKit's
    ``AudioStream`` skips a disabled processor entirely; disabling the inner
    enhancer must keep this wrapper in the path so frame and speech observation
    never go blind.
    """

    # At 50 ms per frame, 12 frames is 0.6 s of continuous speech with no
    # enhanced output - far longer than native warm-up, short enough to react.
    _ENHANCER_SILENCE_FRAMES = 12
    # A transient enhancer glitch must not disable noise reduction forever.
    # Retry only after a long quiet stretch so a broken enhancer cannot drop a
    # word the user is saying right now.
    _ENHANCER_RETRY_AFTER = 300.0
    _ENHANCER_RETRY_SILENCE = 3.0
    # Periodic, low-volume level report. Without it a quiet-but-real mic looks
    # exactly like a dead one in the logs, which made frontend failures hard to
    # tell from enhancer failures.
    _LEVEL_LOG_INTERVAL = 10.0
    _LEVEL_LOG_MIN_PEAK = 0.0005

    def __init__(
        self,
        inner: rtc.FrameProcessor[rtc.AudioFrame] | None = None,
        *,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inner = inner
        self._monotonic = monotonic
        self._enabled = True
        self._enhancer_bypassed = False
        self._bypassed_at: float | None = None
        self._enhancer_probing = False
        self._silent_speech_frames = 0
        self.last_frame_at: float | None = None
        self.last_speech_at: float | None = None
        self.last_closed_at: float | None = None
        self.frame_count = 0
        self._last_level_log_at: float | None = None
        self._level_window_frames = 0
        self._level_window_raw_peak = 0.0
        self._level_window_out_peak = 0.0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = value
        if self._inner is not None:
            self._inner.enabled = value

    @property
    def enhancer_bypassed(self) -> bool:
        return self._enhancer_bypassed

    def bypass_enhancer(
        self, *, raw_peak: float | None = None, out_peak: float | None = None
    ) -> None:
        """Pass raw microphone frames through while continuing to observe them."""
        if self._inner is not None:
            self._inner.enabled = False
        self._enhancer_bypassed = True
        self._bypassed_at = self._monotonic()
        self._enhancer_probing = False
        self._silent_speech_frames = 0
        if raw_peak is None:
            message = (
                "[AudioWatchdog] Bypassing enhancement and passing raw "
                "microphone audio through"
            )
        else:
            message = (
                "[AudioWatchdog] Audio enhancer silenced real speech "
                f"(raw peak {raw_peak:.4f}, output peak {out_peak:.4f}); "
                "passing raw microphone audio through until it recovers"
            )
        logger.warning(message)

    def retry_enhancer(self) -> None:
        """Give a temporarily broken enhancer a fresh chance.

        Called on room reconnect and after a long quiet stretch. Frames keep
        flowing through the wrapper while it is bypassed, so the next speech
        burst re-proves whether enhancement is safe.
        """
        if self._inner is None or not self._enhancer_bypassed:
            return
        self._inner.enabled = True
        self._enhancer_bypassed = False
        self._bypassed_at = None
        self._enhancer_probing = True
        self._silent_speech_frames = 0
        logger.info("[AudioWatchdog] Retrying the audio enhancer after a quiet period")

    def _maybe_retry_enhancer(self, now: float) -> None:
        """Give a temporarily broken enhancer another chance during silence."""
        if not self._enhancer_bypassed:
            return
        if (
            self._bypassed_at is None
            or now - self._bypassed_at < self._ENHANCER_RETRY_AFTER
        ):
            return
        if (
            self.last_speech_at is not None
            and now - self.last_speech_at < self._ENHANCER_RETRY_SILENCE
        ):
            return
        self.retry_enhancer()

    @staticmethod
    def _peak(frame: rtc.AudioFrame) -> float:
        raw = frame.data
        if isinstance(raw, memoryview):
            # LiveKit exposes int16 samples directly (format "h") or raw bytes
            # (format "B"). Only cast byte buffers; casting an int16 memoryview
            # raises TypeError.
            data = raw if raw.format != "B" else raw.cast("h")
        else:
            data = memoryview(raw).cast("h")
        if not data:
            return 0.0
        return max(abs(v) for v in data) / 32768.0

    def _note_levels(self, now: float, raw_peak: float, out_peak: float) -> None:
        """Log a periodic level summary without making decisions from it."""
        self._level_window_frames += 1
        self._level_window_raw_peak = max(self._level_window_raw_peak, raw_peak)
        self._level_window_out_peak = max(self._level_window_out_peak, out_peak)
        if self._last_level_log_at is None:
            self._last_level_log_at = now
            return
        elapsed = now - self._last_level_log_at
        if elapsed < self._LEVEL_LOG_INTERVAL:
            return
        if self._level_window_raw_peak >= self._LEVEL_LOG_MIN_PEAK:
            logger.info(
                "[AudioWatchdog] Audio levels over %.0fs: frames=%d raw_peak=%.4f "
                "out_peak=%.4f bypassed=%s",
                elapsed,
                self._level_window_frames,
                self._level_window_raw_peak,
                self._level_window_out_peak,
                self._enhancer_bypassed,
            )
        self._last_level_log_at = now
        self._level_window_frames = 0
        self._level_window_raw_peak = 0.0
        self._level_window_out_peak = 0.0

    def _process(self, frame: rtc.AudioFrame) -> rtc.AudioFrame:
        now = self._monotonic()
        self.last_frame_at = now
        self.frame_count += 1
        # Track speech for the model-liveness watchdog. Silence is normal and
        # must never be treated as evidence of a broken microphone.
        raw_peak = self._peak(frame)
        if raw_peak >= SPEECH_RMS_THRESHOLD:
            self.last_speech_at = now
        if self._enhancer_bypassed:
            self._maybe_retry_enhancer(now)

        out = frame
        out_peak = raw_peak
        if self._inner is not None and self._enabled:
            try:
                out = self._inner._process(frame)
            except Exception:
                logger.exception(
                    "[AudioWatchdog] Noise-cancellation processor failed; "
                    "passing the original frame through"
                )
                out = frame
            else:
                if out is not frame:
                    out_peak = self._peak(out)

        self._note_levels(now, raw_peak, out_peak)

        if out is frame:
            # No enhancer, an explicit fail-open, or a deliberate bypass: raw
            # microphone audio is already reaching the model.
            self._silent_speech_frames = 0
            self._enhancer_probing = False
            return out

        if raw_peak >= SPEECH_RMS_THRESHOLD and out_peak < max(1e-4, 0.02 * raw_peak):
            self._silent_speech_frames += 1
            # A probe that fails again is cut off after ~100 ms instead of the
            # usual 600 ms, so a retry cannot swallow much of a spoken word.
            threshold = 2 if self._enhancer_probing else self._ENHANCER_SILENCE_FRAMES
            if self._silent_speech_frames >= threshold and not self._enhancer_bypassed:
                self.bypass_enhancer(raw_peak=raw_peak, out_peak=out_peak)
        else:
            self._silent_speech_frames = 0
            self._enhancer_probing = False
        return out

    def note_stream_restart(self) -> None:
        """Mark an input-stream rebuild so a stale frame clock cannot misfire.

        RoomIO does not close a FrameProcessor that was passed as a shared
        instance, so the watchdog must be told about rebinds/reconnects itself.
        """
        self.last_frame_at = None
        self.last_closed_at = self._monotonic()
        self._last_level_log_at = self.last_closed_at
        self._level_window_frames = 0
        self._level_window_raw_peak = 0.0
        self._level_window_out_peak = 0.0

    def _close(self) -> None:
        # RoomIO calls this whenever an input stream or session is torn down.
        # Closing the inner ai-coustics core here destroys its native handle on
        # the event loop (~200 ms stall on Windows) and forces a re-init on the
        # next frame. Keep the core alive for the whole job instead.
        self.note_stream_restart()

    def close_inner(self) -> None:
        """Release the inner enhancer once, when the job really ends."""
        if self._inner is not None:
            self._inner._close()

    def recently_closed(self, *, within: float = 2.0) -> bool:
        """True when RoomIO just closed the stream (a rebind is in progress)."""
        if self.last_closed_at is None:
            return False
        age = self._monotonic() - self.last_closed_at
        return 0 <= age <= within and (
            self.last_frame_at is None or self.last_frame_at < self.last_closed_at
        )

    def _on_stream_info_updated(
        self,
        *,
        room_name: str,
        participant_identity: str,
        publication_sid: str,
    ) -> None:
        if self._inner is not None:
            self._inner._on_stream_info_updated(
                room_name=room_name,
                participant_identity=participant_identity,
                publication_sid=publication_sid,
            )

    def _on_stream_info_cleared(self) -> None:
        if self._inner is not None:
            self._inner._on_stream_info_cleared()

    def _on_credentials_updated(self, *, token: str, url: str) -> None:
        if self._inner is not None:
            self._inner._on_credentials_updated(token=token, url=url)

    def _on_credentials_cleared(self) -> None:
        if self._inner is not None:
            self._inner._on_credentials_cleared()


class AudioFrameWatchdog:
    """Dead-mic detector (Layer 1).

    While a linked participant has a subscribed, unmuted microphone track,
    audio frames must keep arriving (a live mic delivers silence frames too).
    A short gap is ignored; only repeated stalled checks escalate. Escalation
    is deliberately gentle first: ask the frontend to verify its mic, then
    rebind the RoomIO stream, then request a full session restart. Exponential
    backoff and a cooldown prevent a false positive from cascading into a
    healthy session being torn down.
    """

    def __init__(
        self,
        *,
        room: rtc.Room,
        get_room_io: Callable[[], room_io.RoomIO | None],
        processor: WatchdogFrameProcessor,
        notify_frontend: Callable[[str], Awaitable[None]],
        on_escalate: Callable[[str], Awaitable[Any]],
        monotonic: Callable[[], float] = time.monotonic,
        stall_timeout: float = 8.0,
        check_interval: float = 1.0,
        consecutive_stalls: int = 2,
        backoff_base: float = 2.0,
        backoff_cap: float = 30.0,
        escalation_cooldown: float = 45.0,
    ) -> None:
        self._room = room
        self._get_room_io = get_room_io
        self._processor = processor
        self._notify_frontend = notify_frontend
        self._on_escalate = on_escalate
        self._monotonic = monotonic
        self._stall_timeout = stall_timeout
        self._check_interval = check_interval
        self._consecutive_stalls = consecutive_stalls
        self._backoff_base = backoff_base
        self._backoff_cap = backoff_cap
        self._escalation_cooldown = escalation_cooldown
        self._stall_ticks = 0
        self._attempt = 0
        self._next_attempt_at = 0.0
        self._last_action_at = 0.0
        self._recovering = False
        self._armed_at: float | None = None

    def reset(self) -> None:
        """Clear recovery state (called on healthy frames, wake, reconnect)."""
        self._stall_ticks = 0
        self._attempt = 0
        self._next_attempt_at = 0.0
        self._recovering = False
        self._armed_at = None
        # If the last frame predates this timeout, it belongs to a dead stream.
        # Without this, the first tick after a session rebuild could mistake the
        # stale timestamp for a fresh stall and escalate immediately.
        last_frame = self._processor.last_frame_at
        if (
            last_frame is not None
            and self._monotonic() - last_frame > self._stall_timeout
        ):
            self._processor.note_stream_restart()

    def _active_mic_identity(self) -> str | None:
        current_room_io = self._get_room_io()
        if current_room_io is None:
            return None
        linked = current_room_io.linked_participant
        if linked is None:
            return None
        participant = self._room.remote_participants.get(linked.identity)
        if participant is None or not participant_has_live_mic(participant):
            return None
        return linked.identity

    async def tick(self) -> str | None:
        """Run one watchdog check. Returns the action taken, for tests/logs."""
        now = self._monotonic()
        identity = self._active_mic_identity()
        if identity is None:
            # No live, unmuted mic to watch (user muted, left, or relinking).
            if self._recovering:
                logger.info("[AudioWatchdog] Disarmed (no active microphone)")
            self.reset()
            return None

        if self._armed_at is None:
            self._armed_at = now

        # RoomIO closes the processor whenever it closes the input stream. Do
        # not interpret that internal rebind as a dead microphone.
        if self._processor.recently_closed():
            self._stall_ticks = 0
            self._armed_at = now
            return None

        last_frame = self._processor.last_frame_at
        reference = last_frame if last_frame is not None else self._armed_at
        if now - reference <= self._stall_timeout:
            if self._recovering:
                logger.info(
                    "[AudioWatchdog] Mic stream healthy (%d frames received)",
                    self._processor.frame_count,
                )
            self.reset()
            self._armed_at = now
            return None

        # Require a second consecutive stalled check before touching anything.
        self._stall_ticks += 1
        if self._stall_ticks < self._consecutive_stalls:
            logger.warning(
                "[AudioWatchdog] First missed-frame check (%.1fs); waiting for confirmation",
                now - reference,
            )
            return None

        if (
            now < self._next_attempt_at
            or now - self._last_action_at < self._escalation_cooldown
        ):
            return None

        self._attempt += 1
        self._recovering = True
        self._last_action_at = now
        self._next_attempt_at = now + min(
            self._backoff_base * 2 ** (self._attempt - 1), self._backoff_cap
        )
        stalled_for = now - reference
        step = (self._attempt - 1) % 3

        if step == 0:
            logger.warning(
                "[AudioWatchdog] No audio frames for %.1fs - asking the frontend "
                "to verify the microphone (attempt %d)",
                stalled_for,
                self._attempt,
            )
            await self._notify_frontend("mic_check")
            return "notify"

        if step == 1:
            logger.warning(
                "[AudioWatchdog] Still deaf after mic check - rebuilding input "
                "stream (attempt %d)",
                self._attempt,
            )
            current_room_io = self._get_room_io()
            self._processor.note_stream_restart()
            if current_room_io is not None:
                # Only rebind when the link is actually stale; set_participant
                # is a no-op for the same identity, so unset first.
                if current_room_io.linked_participant is None:
                    current_room_io.set_participant(identity)
                else:
                    current_room_io.unset_participant()
                    current_room_io.set_participant(identity)
            return "rebind"

        logger.error(
            "[AudioWatchdog] Microphone still silent - escalating to a full "
            "session restart (attempt %d)",
            self._attempt,
        )
        await self._on_escalate("audio-stall")
        return "escalate"

    async def run(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception:
                logger.exception("[AudioWatchdog] Check failed")
            await asyncio.sleep(self._check_interval)


class SleepWakeDetector:
    """Clock-jump detector (Layer 2).

    Every ``interval`` seconds compare how far the wall clock advanced with
    how far the monotonic clock advanced. A wall-clock jump far beyond the
    monotonic delta proves the machine slept (NTP corrects wall time on wake).

    A large monotonic gap *alone* is NOT sleep: it is a delayed heartbeat, and
    this agent's browser tools can block the event loop for many seconds. The
    old version treated any such stall as sleep and restarted healthy sessions
    mid-conversation.
    """

    def __init__(
        self,
        on_wake: Callable[[float], Awaitable[Any]],
        *,
        monotonic: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        interval: float = 2.0,
        jump_threshold: float = 30.0,
        min_wake_interval: float = 120.0,
    ) -> None:
        self._on_wake = on_wake
        self._monotonic = monotonic
        self._wall = wall
        self._interval = interval
        self._jump_threshold = jump_threshold
        self._min_wake_interval = min_wake_interval
        self._last_mono = monotonic()
        self._last_wall = wall()
        self._last_wake_at: float | None = None

    async def tick(self) -> float | None:
        """Run one heartbeat. Returns the detected gap in seconds, if any."""
        mono = self._monotonic()
        wall = self._wall()
        mono_delta = mono - self._last_mono
        wall_delta = wall - self._last_wall
        self._last_mono = mono
        self._last_wall = wall

        # Only a forward wall-clock jump beyond the monotonic elapsed time is
        # evidence of sleep. Ignore delayed heartbeats entirely.
        gap = wall_delta - mono_delta
        if gap > self._jump_threshold:
            now = mono
            if (
                self._last_wake_at is not None
                and now - self._last_wake_at < self._min_wake_interval
            ):
                logger.info(
                    "[SleepDetector] Ignoring repeated wake signal during cooldown"
                )
                return None
            self._last_wake_at = now
            logger.info(
                "[SleepDetector] Sleep/wake detected (clock gap %.1fs) - "
                "proactively resetting mic and session",
                gap,
            )
            await self._on_wake(gap)
            return gap
        return None

    async def run(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception:
                logger.exception("[SleepDetector] Check failed")
            await asyncio.sleep(self._interval)


class ModelLivenessWatchdog:
    """End-to-end liveness at the provider boundary (Layer 3 observation point).

    There are two distinct failures that used to look identical:

    * **Provider dead.** The providers emit no events at all - a WebSocket died,
      the session is wedged, or the model never started. Fix: rebuild the whole
      ``AgentSession``.
    * **Audio input path broken.** Providers are alive (metrics/state events
      keep arriving) but never see the user speak. Frames reach the agent and
      the raw mic has speech, yet the model receives no speech signal. Rebuilding
      the providers cannot fix this; it only recreates the same broken input
      link. Fix: repair the mic -> model path (enhancer/bind) first.

    Both signals require recent *raw* speech, so a quiet room is always healthy.
    """

    def __init__(
        self,
        *,
        processor: WatchdogFrameProcessor,
        on_stalled: Callable[[str], Awaitable[Any]],
        on_audio_stalled: Callable[[str], Awaitable[Any]] | None = None,
        has_live_mic: Callable[[], bool] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        interval: float = 5.0,
        speech_window: float = 30.0,
        no_activity_timeout: float = 25.0,
        audio_stall_timeout: float = 25.0,
        cooldown: float = 90.0,
    ) -> None:
        self._processor = processor
        self._on_stalled = on_stalled
        self._on_audio_stalled = on_audio_stalled
        self._has_live_mic = has_live_mic
        self._monotonic = monotonic
        self._interval = interval
        self._speech_window = speech_window
        self._no_activity_timeout = no_activity_timeout
        self._audio_stall_timeout = audio_stall_timeout
        self._cooldown = cooldown
        now = monotonic()
        self._last_activity_at = now
        self._last_audio_heard_at = now
        self._last_provider_trigger_at: float | None = None
        self._last_audio_trigger_at: float | None = None
        self._tool_count = 0
        self._tool_started_at: float | None = None
        self._max_tool_runtime = 180.0
        self._hold_count = 0
        self._hold_started_at: float | None = None
        self._max_hold_runtime = 120.0

    def hold(self) -> None:
        """Freeze both timers while a known slow operation is in progress.

        The opening greeting is the main case: a provider reply can take a few
        seconds to create a generation. If the watchdog ticks during that gap
        it mistakes a slow start for a dead provider and rebuilds the session.
        """
        now = self._monotonic()
        if self._hold_count == 0:
            self._hold_started_at = now
        self._hold_count += 1

    def release(self) -> None:
        self._hold_count = max(0, self._hold_count - 1)
        if self._hold_count == 0:
            self._hold_started_at = None

    def tool_started(self) -> None:
        """Browser tools can block a model response for a long time by design."""
        now = self._monotonic()
        if self._tool_count == 0:
            self._tool_started_at = now
        self._tool_count += 1
        self.note_activity()

    def tool_ended(self) -> None:
        self._tool_count = max(0, self._tool_count - 1)
        if self._tool_count == 0:
            self._tool_started_at = None
        self.note_activity()

    def note_activity(self) -> None:
        """Any provider event proves the realtime session itself is alive."""
        self._last_activity_at = self._monotonic()

    def note_audio_heard(self) -> None:
        """A transcript or provider speech-start proves audio reached the model."""
        now = self._monotonic()
        self._last_audio_heard_at = now
        self._last_activity_at = now

    def note_transcript(self) -> None:
        """Backward-compatible alias used by transcript-capable pipelines."""
        self.note_audio_heard()

    def reset(self) -> None:
        now = self._monotonic()
        self._last_activity_at = now
        self._last_audio_heard_at = now
        self._last_provider_trigger_at = None
        self._last_audio_trigger_at = None

    async def tick(self) -> str | None:
        """Return the recovery action taken, if any (useful in tests/logs)."""
        now = self._monotonic()
        if self._hold_count > 0 and self._hold_started_at is not None:
            if now - self._hold_started_at <= self._max_hold_runtime:
                # A known slow operation (usually the opening greeting) owns the
                # model. Do not treat its quiet period as a dead provider.
                self._last_activity_at = now
                self._last_audio_heard_at = now
                return None
            logger.warning(
                "[ModelLiveness] Hold exceeded %.0fs; resuming liveness checks",
                self._max_hold_runtime,
            )
            self._hold_count = 0
            self._hold_started_at = None

        if (
            self._tool_count > 0
            and self._tool_started_at is not None
            and now - self._tool_started_at <= self._max_tool_runtime
        ):
            # A tool call is deliberately keeping the LLM quiet. Hold both timers
            # instead of restarting the session mid-task.
            self._last_activity_at = now
            self._last_audio_heard_at = now
            return None

        # The browser/console participant can leave while old speech is still
        # inside the window. With nobody in the room there is no audio path to
        # repair and no reason to rebuild providers: reconnect will relink.
        if self._has_live_mic is not None and not self._has_live_mic():
            self._last_activity_at = now
            self._last_audio_heard_at = now
            return None

        last_speech = self._processor.last_speech_at
        if last_speech is None or now - last_speech > self._speech_window:
            return None

        provider_idle = now - self._last_activity_at
        if provider_idle < self._no_activity_timeout:
            # Provider is alive. If it has not heard a word of recent speech,
            # the fault is in the audio input path, not in the providers.
            if (
                self._on_audio_stalled is not None
                and now - self._last_audio_heard_at >= self._audio_stall_timeout
                and (
                    self._last_audio_trigger_at is None
                    or now - self._last_audio_trigger_at >= self._cooldown
                )
            ):
                self._last_audio_trigger_at = now
                logger.warning(
                    "[ModelLiveness] Speech reaches the agent but the model has "
                    "heard nothing for %.0fs - repairing the audio input path "
                    "(not the session)",
                    now - self._last_audio_heard_at,
                )
                await self._on_audio_stalled("audio-path-stalled")
                return "audio-path-stalled"
            return None

        # No provider activity at all while the user is speaking: the realtime
        # session itself is dead and must be rebuilt.
        if (
            self._last_provider_trigger_at is not None
            and now - self._last_provider_trigger_at < self._cooldown
        ):
            return None
        self._last_provider_trigger_at = now
        logger.error(
            "[ModelLiveness] Providers have produced no events for %.0fs while "
            "the user is speaking - restarting the session",
            provider_idle,
        )
        await self._on_stalled("provider-stalled")
        return "provider-stalled"

    async def run(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception:
                logger.exception("[ModelLiveness] Check failed")
            await asyncio.sleep(self._interval)


class GreetingController:
    """Retry the opening line without letting its quiet gap look like a dead model.

    A cold provider connection can miss an early ``generate_reply`` window even
    though the session is healthy. Retrying a few times is cheaper - and far less
    disruptive - than rebuilding the whole session. The liveness watchdog is
    held for the duration so it cannot "repair" a provider that is merely slow
    to start.
    """

    def __init__(
        self,
        liveness: ModelLivenessWatchdog,
        *,
        instructions: str,
        attempts: int = 3,
        retry_delay: float = 2.0,
        attempt_timeout: float = 12.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._liveness = liveness
        self._instructions = instructions
        self._attempts = attempts
        self._retry_delay = retry_delay
        self._attempt_timeout = attempt_timeout
        self._sleep = sleep
        self._pending = True
        self._lock = asyncio.Lock()

    @property
    def pending(self) -> bool:
        """Whether the opening line still needs to be delivered."""
        return self._pending

    def mark_heard(self) -> None:
        """Stop greeting once the user has spoken; their turn wins."""
        self._pending = False

    async def deliver(self, get_session: Callable[[], Any]) -> bool:
        if not self._pending:
            return False
        async with self._lock:
            session = get_session()
            if session is None or not self._pending:
                return False

            self._liveness.hold()
            try:
                for attempt in range(1, self._attempts + 1):
                    logger.info("[Greeting] Opening line attempt %d", attempt)
                    try:
                        handle = session.generate_reply(instructions=self._instructions)
                    except Exception as exc:
                        logger.warning(
                            "[Greeting] Could not start opening line (attempt %d): %s",
                            attempt,
                            exc,
                        )
                    else:
                        try:
                            await asyncio.wait_for(
                                handle.wait_for_playout(), timeout=self._attempt_timeout
                            )
                        except TimeoutError:
                            # A dropped provider generation can leave the speech
                            # handle pending forever. Interrupt it so the retry
                            # gets a clean turn instead of waiting until the
                            # frontend times out and disconnects the room.
                            logger.warning(
                                "[Greeting] Opening line produced no audio within "
                                "%.0fs (attempt %d); retrying",
                                self._attempt_timeout,
                                attempt,
                            )
                            try:
                                handle.interrupt(force=True)
                            except Exception:
                                logger.exception(
                                    "[Greeting] Could not interrupt a stalled opening line"
                                )
                            error = TimeoutError("opening line playout timed out")
                        else:
                            error = handle.exception()
                        if error is None:
                            self._pending = False
                            self._liveness.note_activity()
                            logger.info("[Greeting] Opening line delivered")
                            return True
                        logger.warning(
                            "[Greeting] Opening line failed (attempt %d): %s",
                            attempt,
                            error,
                        )

                    if not self._pending:
                        # A transcript arrived mid-retry. Do not talk over the user.
                        break
                    if attempt < self._attempts:
                        await self._sleep(self._retry_delay * attempt)
                return False
            finally:
                self._liveness.release()


class ReplyNudge:
    """Ask Gemini to answer a user turn it heard but never replied to.

    Gemini's built-in VAD can end a user turn without creating a generation,
    especially on a freshly rebuilt provider session. The liveness watchdog
    counts user speech as activity, so it cannot detect this "heard but silent"
    state. A single delayed nudge unblocks the conversation; it is cancelled as
    soon as the agent starts speaking, adds an assistant transcript, or starts
    a tool, so it never talks over work already in progress.
    """

    def __init__(
        self,
        *,
        delay: float = 8.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._delay = delay
        self._sleep = sleep
        self._token = 0
        self._task: asyncio.Task[None] | None = None

    def cancel(self) -> None:
        """Discard any pending nudge, including one from an older session."""
        self._token += 1
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()

    def arm(self, get_session: Callable[[], Any]) -> asyncio.Task[None] | None:
        """Start a one-shot timer after the end of a real user turn."""
        self.cancel()
        token = self._token
        self._task = asyncio.create_task(self._run(token, get_session))
        return self._task

    async def _run(self, token: int, get_session: Callable[[], Any]) -> None:
        try:
            await self._sleep(self._delay)
        except asyncio.CancelledError:
            return
        if token != self._token:
            return

        session = get_session()
        if session is None or getattr(session, "current_speech", None) is not None:
            return

        logger.warning(
            "[ReplyNudge] User turn was heard but no reply started; nudging the model"
        )
        try:
            session.generate_reply(
                instructions="Respond now to the user's last message."
            )
        except Exception:
            logger.exception("[ReplyNudge] Could not nudge the model")
        finally:
            if token == self._token:
                self._task = None


class AudioPathRecovery:
    """Repair a silent microphone -> model path without rebuilding providers.

    Rebuilding the session does not help when frames arrive at the
    agent but are dropped before the provider. This ladder is deliberately
    ordered cheapest-first:

    1. bypass the audio enhancer if it is silencing real speech;
    2. rebind RoomIO's audio input to the live participant (unset then set);
    3. only then ask the supervisor for a full session restart.

    Every step is rate-limited so a slow provider can never cause a restart
    loop. A deliberately muted participant is never repaired or unmuted: no live
    mic means no repair. Once the model hears the user again, :meth:`reset`
    starts the ladder over.
    """

    def __init__(
        self,
        *,
        room: rtc.Room,
        get_room_io: Callable[[], room_io.RoomIO | None],
        processor: WatchdogFrameProcessor,
        on_restart: Callable[[str], Awaitable[Any]],
        monotonic: Callable[[], float] = time.monotonic,
        cooldown: float = 30.0,
        rebind_attempts: int = 2,
        has_live_mic: Callable[[], bool] | None = None,
    ) -> None:
        self._room = room
        self._get_room_io = get_room_io
        self._processor = processor
        self._on_restart = on_restart
        self._monotonic = monotonic
        self._cooldown = cooldown
        self._rebind_attempts = rebind_attempts
        self._has_live_mic = has_live_mic
        self._attempt = 0
        self._next_attempt_at = 0.0

    def reset(self) -> None:
        """Called when speech reaches the model and the audio path is healthy."""
        self._attempt = 0
        self._next_attempt_at = 0.0

    def _live_identity(self) -> str | None:
        current = self._get_room_io()
        linked = current.linked_participant if current is not None else None
        if linked is not None:
            participant = self._room.remote_participants.get(linked.identity)
            if participant is not None and participant_has_live_mic(participant):
                return linked.identity
        for identity, participant in self._room.remote_participants.items():
            if participant_has_live_mic(participant):
                return identity
        return None

    async def recover(self, reason: str = "audio-path-stalled") -> str | None:
        """Run the next repair step. Returns the step name for tests/logs."""
        if self._has_live_mic is not None and not self._has_live_mic():
            logger.info(
                "[AudioPath] No live unmuted mic; leaving the user's mute alone"
            )
            return None
        if self._live_identity() is None:
            logger.info("[AudioPath] No live unmuted mic to repair; skipping")
            return None

        now = self._monotonic()
        if now < self._next_attempt_at:
            return None
        self._attempt += 1
        self._next_attempt_at = now + self._cooldown

        if self._attempt == 1 and not self._processor.enhancer_bypassed:
            logger.warning(
                "[AudioPath] No transcripts despite speech - bypassing the "
                "audio enhancer to pass raw microphone audio through"
            )
            self._processor.bypass_enhancer()
            return "bypass"

        if self._attempt <= self._rebind_attempts + 1:
            identity = self._live_identity()
            current = self._get_room_io()
            logger.warning(
                "[AudioPath] Enhancing was not the cause - rebinding the RoomIO "
                "audio input to the live participant (attempt %d, identity %s)",
                self._attempt,
                identity,
            )
            self._processor.note_stream_restart()
            if current is not None and identity is not None:
                # The stream-level setter no-ops when the identity is unchanged.
                # Always unset first so the microphone subscription is really
                # rebuilt, not just relabelled.
                current.unset_participant()
                current.set_participant(identity)
            return "rebind"

        logger.error(
            "[AudioPath] Audio input repair failed (%s) - escalating to a full "
            "session restart",
            reason,
        )
        await self._on_restart(reason)
        return "restart"


class IdleSessionRecycler:
    """Replace provider sockets that have been idle long enough to go stale.

    STT and TTS WebSocket connections are not meant to stay open for hours.
    Without this, returning to a long-idle console produces "no transcript"
    alarms
    before the watchdog finally rebuilds the provider. Recycling during silence
    is invisible to the user because the opening greeting is not repeated.

    The gate is participant presence, not an un-muted microphone: a muted or
    suspended tab still leaves a stale provider that must be refreshed.
    """

    def __init__(
        self,
        *,
        on_idle: Callable[[str], Awaitable[Any]],
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        has_participant: Callable[[], bool] | None = None,
        interval: float = 60.0,
        idle_after: float = 480.0,
    ) -> None:
        self._on_idle = on_idle
        self._monotonic = monotonic
        self._sleep = sleep
        self._has_participant = has_participant
        self._interval = interval
        self._idle_after = idle_after
        self._last_activity_at = monotonic()

    def note_activity(self) -> None:
        """Any real user turn postpones recycling."""
        self._last_activity_at = self._monotonic()

    def reset(self) -> None:
        self._last_activity_at = self._monotonic()

    @property
    def idle_for(self) -> float:
        """Seconds since the last real user/provider activity."""
        return self._monotonic() - self._last_activity_at

    def is_idle(self) -> bool:
        return self.idle_for >= self._idle_after

    async def tick(self) -> str | None:
        if not self.is_idle():
            return None
        if self._has_participant is not None and not self._has_participant():
            # Nobody to disturb; the reconnect handler will recycle if needed.
            return None
        self.reset()
        logger.info(
            "[IdleRecycler] No user turn for %.0fs - refreshing provider "
            "sockets before they go stale",
            self._idle_after,
        )
        await self._on_idle("idle-refresh")
        return "idle-refresh"

    async def run(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception:
                logger.exception("[IdleRecycler] Check failed")
            await self._sleep(self._interval)


def _permanent_provider_error_reason(error: Any) -> str | None:
    """Name a provider failure that rebuilding the session cannot fix."""
    parts: list[str] = []
    current = error
    seen: set[int] = set()
    for _ in range(5):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        parts.append(str(current))
        current = getattr(current, "error", None) or getattr(current, "__cause__", None)
    text = " ".join(parts).lower()

    quota = (
        "maxgatewaycredits" in text
        or "insufficient_quota" in text
        or "billing_hard_limit_reached" in text
        or "credit_balance_exhausted" in text
        or "no credits remaining" in text
        or ("credit" in text and "quota" in text and "exhaust" in text)
        or "exceeded your current quota" in text
        or ("resource_exhausted" in text and "quota" in text)
        or ("429" in text and "quota" in text)
    )
    if quota:
        return "provider-quota-exhausted"

    authentication = (
        "invalid_api_key" in text
        or "api_key_invalid" in text
        or "api key not valid" in text
        or "incorrect api key" in text
        or "invalid authorization token" in text
        or "permission_denied" in text
    )
    if authentication:
        return "provider-authentication-failed"
    return None


class SessionSupervisor:
    """Self-healing AgentSession lifecycle owner (Layer 3).

    ``start_session(chat_ctx)`` must build and start a fresh AgentSession,
    carrying ``chat_ctx`` (the previous session's history) when given. The
    supervisor:

    - listens to each session's ``error``/``close`` events and ignores events
      from superseded sessions, so listeners never double-fire;
    - coalesces concurrent recovery triggers behind a single-flight lock;
    - retries session startup with backoff, and trips a circuit breaker after
      ``max_restarts`` within ``restart_window`` seconds so a broken setup
      cannot crash-loop forever.
    """

    def __init__(
        self,
        start_session: Callable[[Any], Awaitable[Any]],
        *,
        on_restarted: Callable[[str], Awaitable[Any]] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        max_restarts: int = 6,
        restart_window: float = 600.0,
        close_timeout: float = 10.0,
        start_attempts: int = 3,
        retry_delay: float = 2.0,
        history_limit: int | None = 24,
    ) -> None:
        self._start_session = start_session
        self._on_restarted = on_restarted
        self._monotonic = monotonic
        self._sleep = sleep
        self._max_restarts = max_restarts
        self._restart_window = restart_window
        self._close_timeout = close_timeout
        self._start_attempts = start_attempts
        self._retry_delay = retry_delay
        self._history_limit = history_limit
        self._session: Any = None
        self._lock = asyncio.Lock()
        self._restarts: deque[float] = deque()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closed = False
        self._permanent_error: str | None = None

    @property
    def session(self) -> Any:
        return self._session

    async def initialize(self) -> Any:
        self._session = await self._start_session(None)
        self._attach(self._session)
        logger.info("[SessionSupervisor] Initial session started")
        return self._session

    def _spawn(self, coro: Awaitable[Any]) -> None:
        task = asyncio.create_task(coro)  # type: ignore[arg-type]
        self._tasks.add(task)

        def _done(t: asyncio.Task[Any]) -> None:
            self._tasks.discard(t)
            if not t.cancelled() and t.exception():
                logger.error(
                    "[SessionSupervisor] Recovery task failed: %s", t.exception()
                )

        task.add_done_callback(_done)

    def _attach(self, session: Any) -> None:
        def on_error(ev: Any) -> None:
            if session is not self._session:
                return
            error = getattr(ev, "error", None)
            reason = _permanent_provider_error_reason(error)
            if reason is not None:
                if self._permanent_error is None:
                    self._permanent_error = reason
                    guidance = (
                        "Wait for the billing cycle to reset, upgrade the plan, or "
                        "configure a provider with its own API key"
                        if reason == "provider-quota-exhausted"
                        else "Check the provider API key in .env.local"
                    )
                    logger.error(
                        "[SessionSupervisor] Permanent provider error (%s); restarts "
                        "disabled. %s: %s",
                        reason,
                        guidance,
                        error,
                    )
                return
            if getattr(error, "recoverable", True):
                logger.warning("[SessionSupervisor] Recoverable error: %s", error)
                return
            logger.error(
                "[SessionSupervisor] Unrecoverable session error: %s - restarting",
                error,
            )
            self._spawn(self.recover("unrecoverable-error"))

        def on_close(ev: Any) -> None:
            if session is not self._session:
                return
            reason = getattr(ev, "reason", None)
            if self._permanent_error is not None:
                logger.info(
                    "[SessionSupervisor] Session closed (%s); %s suppresses restart",
                    reason,
                    self._permanent_error,
                )
                return
            if reason == CloseReason.ERROR:
                logger.error(
                    "[SessionSupervisor] Session closed with error - restarting"
                )
                self._spawn(self.recover("session-closed-error"))
            else:
                logger.info("[SessionSupervisor] Session closed (%s)", reason)

        session.on("error", on_error)
        session.on("close", on_close)

    async def recover(self, reason: str) -> bool:
        """Rebuild the session. Returns True when a new session is running."""
        if self._closed:
            return False
        if self._permanent_error is not None:
            logger.info(
                "[SessionSupervisor] Recovery suppressed (%s): %s",
                reason,
                self._permanent_error,
            )
            return False
        if self._lock.locked():
            logger.info(
                "[SessionSupervisor] Recovery already in progress; "
                "coalescing trigger (%s)",
                reason,
            )
            return False
        async with self._lock:
            now = self._monotonic()
            while self._restarts and now - self._restarts[0] > self._restart_window:
                self._restarts.popleft()
            if len(self._restarts) >= self._max_restarts:
                logger.error(
                    "[SessionSupervisor] Circuit breaker open: %d restarts in "
                    "%.0fs. Not restarting again; check the logs above for the "
                    "underlying failure.",
                    len(self._restarts),
                    self._restart_window,
                )
                return False

            old = self._session
            # Detach first so events emitted while the old session closes are
            # ignored by the handlers above.
            self._session = None
            history = getattr(old, "history", None) if old is not None else None
            if history is not None and self._history_limit is not None:
                truncate = getattr(history, "truncate", None)
                if truncate is not None:
                    # A dead provider can reject an oversized context. Replaying
                    # that exact context into a fresh session would fail
                    # identically, so keep only recent turns.
                    try:
                        history = truncate(max_items=self._history_limit)
                        logger.info(
                            "[SessionSupervisor] Trimmed history to %d items "
                            "before restart",
                            self._history_limit,
                        )
                    except Exception:
                        logger.exception("Could not trim chat history on restart")
            if old is not None:
                try:
                    await asyncio.wait_for(old.aclose(), self._close_timeout)
                except Exception:
                    logger.exception(
                        "[SessionSupervisor] Failed to close the old session cleanly"
                    )

            new = None
            for attempt in range(1, self._start_attempts + 1):
                try:
                    new = await self._start_session(history)
                    break
                except Exception:
                    logger.exception(
                        "[SessionSupervisor] Session start attempt %d/%d failed",
                        attempt,
                        self._start_attempts,
                    )
                    if attempt < self._start_attempts:
                        await self._sleep(self._retry_delay * attempt)
            if new is None:
                logger.error(
                    "[SessionSupervisor] Giving up after %d start attempts (%s)",
                    self._start_attempts,
                    reason,
                )
                return False

            self._session = new
            self._attach(new)
            self._restarts.append(now)
            logger.info(
                "[SessionSupervisor] Session restarted successfully (%s)", reason
            )
            if self._on_restarted is not None:
                try:
                    await self._on_restarted(reason)
                except Exception:
                    logger.exception("[SessionSupervisor] on_restarted hook failed")
            return True

    async def aclose(self) -> None:
        """Stop supervising and close the current session (job shutdown)."""
        self._closed = True
        for task in list(self._tasks):
            task.cancel()
        old = self._session
        self._session = None
        if old is not None:
            try:
                await asyncio.wait_for(old.aclose(), self._close_timeout)
            except Exception:
                logger.exception("[SessionSupervisor] Failed to close session")
