"""Locked voice configuration for Jarvis.

This is the single source of truth for Jarvis's hearing and speaking model.
Jarvis uses the Google Gemini Live Realtime plugin with its own API key: the
same model listens to microphone audio and streams audio responses directly.
That keeps the JarvisV3-style realtime audio path and immediate audio deltas
while using LiveKit's browser microphone and playback transport.

The active voice is `Charon`, the lowest-pitch clearly male voice in the live
``gemini-3.8-live`` auditions. The earlier `en-gb-concierge-1` setting read as
too high/feminine in the actual room, so it was rejected. Google's `en-GB`
Extended Library voices all measured high in the same realtime audition; the
system instructions now ask `Charon` to deliver the lines with formal British
butler diction. The previously auditioned OpenAI `ash` voice remains preferred
if OpenAI billing is restored; see ``voice_samples/realtime/README.txt``. The
voice and turn settings are deliberately fixed here so tests, restarts, and
recovery rebuilds all recreate the same Jarvis voice. Do not replace them
without an explicit user decision.
"""

# Direct Google Realtime uses the bare Gemini API model ID. The plugin reads
# GOOGLE_API_KEY from the environment and talks to the Gemini API itself.
REALTIME_MODEL = "gemini-3.8-live"
REALTIME_VOICE = "Charon"
REALTIME_MODALITIES = ["AUDIO"]
REALTIME_API_VERSION = "v1beta"

# Gemini 3.8 defaults to NON_BLOCKING tool behavior, which can let the model
# keep speaking while a browser tool runs. Jarvis must wait for the actual
# tool result before describing an action as done, so block on tools.
REALTIME_TOOL_BEHAVIOR = "BLOCKING"

VOICE_DESCRIPTION = (
    "Google Gemini Live Charon; direct plugin, native streamed speech, "
    "formal British butler delivery"
)


def voice_descriptor() -> str:
    """Return the provider-qualified descriptor for logs and diagnostics."""
    return f"google/{REALTIME_MODEL}:{REALTIME_VOICE}"
