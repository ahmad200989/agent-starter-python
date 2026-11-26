Jarvis voice audition set
=========================

All OpenAI Realtime samples were generated through LiveKit Inference with:

  model = openai/gpt-realtime-2.1
  prompt = "In a calm, formal butler tone, say exactly: Good evening, sir. Jarvis at your service. How may I assist you today?"
  audio = PCM16, mono, 24 kHz

The Deepgram sample is a TTS comparison, not a Realtime voice. It uses
deepgram/aura-2:draco with language en-GB and the same spoken text.

These audition files are a historical snapshot from before the LiveKit
Inference credit quota was exhausted. The preferred runtime voice is still
OpenAI Realtime gpt-realtime-2.1 with voice ash, but OpenAI account credits are
also exhausted. The active runtime fallback is direct Gemini Live with
gemini-3.8-live and voice Charon until OpenAI billing is restored.

F0 is a rough autocorrelation estimate of median speaking pitch in Hz. Lower is
generally deeper. It is a screening aid, not a quality score; listen to the WAV.

Voice        F0 (Hz)   Duration   SHA256(PCM, first 16)   File
------------------------------------------------------------------------------------------
ash          109.1     5.80s      03f97f9e655412dd        openai-realtime-ash.wav
draco        111.1     4.85s      cc499ebf915758d8        deepgram-aura2-draco-en-GB.wav
echo         117.1     6.25s      47ca3cde061b38e1        openai-realtime-echo.wav
cedar        125.3     6.15s      5561afd5c439cc0e        openai-realtime-cedar.wav
alloy        131.5     5.30s      dffab8708dfdd486        openai-realtime-alloy.wav
verse        142.0     5.50s      93b2597f6a9b8487        openai-realtime-verse.wav
shimmer      150.9     6.20s      eb6c820b167c16c3        openai-realtime-shimmer.wav
coral        184.6     5.75s      ab94b7bbdd2cfd50        openai-realtime-coral.wav
sage         187.5     6.30s      f6af6f301e9cbea0        openai-realtime-sage.wav
marin        190.5     5.65s      74a716e3ac72c142        openai-realtime-marin.wav
ballad       220.2     6.00s      9856e08e5e23aabf        openai-realtime-ballad.wav

CHOSEN: ash - deepest Realtime option, selected after audition.

Other deep Realtime candidates (closest to a formal male butler):
  1. cedar  - deep and OpenAI-recommended for best quality
  2. alloy  - neutral/deep, less baritone than ash/cedar
  3. verse  - moderately deep
  4. echo   - previous runtime voice, included for A/B comparison

Higher-pitched Realtime options (unlikely Jarvis fits):
  ballad, coral, marin, sage

Hybrid option:
  deepgram/aura-2:draco has pitch very close to ash/echo, but it requires a
  separate TTS stage. That trades some latency for the previously auditioned
  British-baritone sound.
