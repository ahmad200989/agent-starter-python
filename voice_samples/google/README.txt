Google Gemini Live voice audition set
=====================================

These samples use the same realtime path as Jarvis:

  model = gemini-3.8-live
  voice = <voice below>
  prompt = "In a calm, formal butler tone, say exactly: Good evening, sir.
            Jarvis at your service. How may I assist you today?"
  audio = PCM16, mono, 24 kHz, captured from the Gemini Live audio stream

They are live Realtime samples, not static TTS renders. The active runtime
voice is Charon, the lowest-pitch clearly male voice in this set. The two
"-british-check" samples were generated with an added instruction to use a
deep, resonant British male voice with formal butler diction.

F0 is a rough autocorrelation estimate of median speaking pitch in Hz from this
short utterance. It is a screening aid, not a quality score; listen to the WAV.

Voice                    F0 (Hz)   Duration   Description                         File
-----------------------------------------------------------------------------------------
Charon                    121.8     5.30s      Informative, steady, low pitch      google-3.8-live-charon.wav (ACTIVE)
Alnilam                   128.3     5.08s      Firm, direct, commanding           google-3.8-live-alnilam.wav
Algieba                   161.6     6.84s      Smooth, relaxed, polished          google-3.8-live-algieba.wav
Algenib                   189.8     5.23s      Gravelly, grounded, hard-hitting   google-3.8-live-algenib.wav
en-gb-concierge-1         192.0     5.60s      High/feminine in live room          google-3.8-live-en-gb-concierge-1.wav (REJECTED)
en-gb-podcaster-11        192.8     4.93s      Liverpool, low metadata             google-3.8-live-en-gb-podcaster-11.wav
en-gb-advisor-3           196.7     4.89s      Bristol, low metadata              google-3.8-live-en-gb-advisor-3.wav
en-gb-concierge-10        203.4     5.76s      Liverpool, deep metadata            google-3.8-live-en-gb-concierge-10.wav
en-gb-advisor-9           205.1     4.60s      Glasgow, low metadata              google-3.8-live-en-gb-advisor-9.wav
en-us-neno                206.0     5.17s      Deep metadata, American            google-3.8-live-en-us-neno.wav
en-gb-storyteller-4       210.5     5.07s      Bristol, deep metadata             google-3.8-live-en-gb-storyteller-4.wav
en-gb-concierge-12        228.6     4.80s      Newcastle, crisp metadata          google-3.8-live-en-gb-concierge-12.wav

British-prompt check
-----------------------------------------------------------------------------------------
Charon + British prompt   133.3     5.38s      Deep male, formal British delivery  google-3.8-live-charon-british-check.wav
Alnilam + British prompt  132.6     5.40s      Deep male, formal British delivery  google-3.8-live-alnilam-british-check.wav

Why Charon
-----------------------------------------------------------------------------------------
Google's own metadata labels every tested en-GB Extended Library voice as
"male" and "low", but their measured F0 is 192-229 Hz in this realtime path,
and en-gb-concierge-1 sounded too high/feminine in the live room. Charon is
the deepest clearly male option that Gemini Live actually serves. The runtime
agent instructions supply the formal British butler delivery that the voice
library could not provide.

Custom Voice Design previews were also generated, but Gemini Live rejected
those voice IDs with "Replicated voice is not supported for this model", so
they are not usable in this realtime agent.

Sources:
- LiveKit Gemini Live plugin docs: https://docs.livekit.io/agents/models/realtime/gemini/
- Google Live API voice docs: https://ai.google.dev/gemini-api/docs/live-api/capabilities
- Google prebuilt voice list: https://ai.google.dev/gemini-api/docs/speech-generation#prebuilt-voices
