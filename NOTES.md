# Hold Assistant — progress notes

## Idea
Call a service center from the iPhone, move the call to the Mac, and let the Mac
listen to the hold queue: filter music and repeated recordings, send periodic
updates to the phone, and alert the user when a live agent answers.

## Verified on 2026-12-14 (macOS 15.6, Apple Silicon)
- A call dialed on the iPhone can be moved to the Mac; the iPhone stays fully usable,
  including music playback (Spotify), while the call audio runs on the Mac.
- Closing the MacBook lid drops the call. The Mac must stay open and awake.
- Call audio is played by the `avconferenced` process.
- `capture/holdtap` (Core Audio process tap) records the call audio:
  - works with the Mac volume at zero
  - `--pid $(pgrep avconferenced)` records only the call, not other Mac audio
  - `--mute` silences the call on the speakers while still recording it
- Terminal needs "System Audio Recording Only" permission
  (System Settings > Privacy & Security > Screen & System Audio Recording).

## Design decisions
- Learning phase: the user listens for at least 2 minutes until the hold loop
  is seen repeating; after that every known recording is ignored.
- Unknown voice after learning: alert the user immediately, and in parallel play a
  pre-recorded "hello?" into the call. No reply = recording (add to catalog).
  Reply = live agent: play "just a second, I'm here" and alert strongly.
- The user moves the call back to the iPhone manually (one tap).
- Number-only differences ("you are number 7 in line") count as the same recording;
  the numbers feed the periodic updates.

## Added on 2026-12-15 (not yet tested on the Mac)
- `capture/holdtap --stream`: 16 kHz mono 16-bit PCM to stdout, for live processing.
- `brain/` (Python 3.12, managed with uv): Silero VAD (ONNX, MIT) + level,
  segmented into silence / speech / sound(music) in 512 ms windows.
  `brain/monitor.py` prints segments live from the stream, or from a WAV.
  Processes 20 s of audio in under a second, so it keeps up in real time.

## First real hold recording (2026-12-15, hold_2.wav, labels in data/labels.csv)
- 150 s of hold music: no false speech detections.
- Music loop gaps of exactly 3.6 s, ~116 s apart: usable for loop detection.
- Live agent greeting detected as SPEECH at 155.6 s.
- User moved the call to the iPhone 5.4 s later (161 s). From then on the tap
  delivers exact digital zeros: a reliable "call left the Mac" signal.
- Forced stop of the old build left a WAV header with 0 frames; data was recoverable.
  Fixed: SIGTERM and SIGHUP now stop cleanly too.

## Session 2026-12-15 evening (autonomous hour)
- `brain/fingerprint.py`: audio fingerprints (Haitsma-Kalker, 32 bits per 16 ms frame,
  telephone band). Decides "heard before in this call" directly from audio, no transcription.
  Measured on our recordings: replays BER 0.17-0.36, unrelated audio 0.42+, threshold 0.38.
- `brain/hold_tracker.py`: learning phase, learned, unknown speech alert, call left the Mac.
  Learning ends after >= 120 s AND >= 90% of the last 20 s of sound was heard before
  (no exact loop length needed; music that repeats inside itself is fine).
- `brain/replay.py`: runs the tracker on a WAV or live from `holdtap --stream`.
  hold_2.wav: learned at 2:00, agent alert at 2:36.7 (agent started 2:35.6, ~1.1 s),
  call left the Mac at 2:43. Runs ~60x real time.
- `brain/transcribe.py`: Hebrew transcription with ivrit-ai/whisper-large-v3-turbo-ct2
  (faster-whisper). Written, not yet run (model download is blocked in the cloud sandbox).
- `scripts/mac_check.sh`: one command for all Mac-side checks, log in logs/mac_check.log.
- `docs/audio_injection.md`: playing the probe into the call. Route A (speakers -> mic,
  no install) to test first; route B (virtual mic driver) only with approval.
- hold_1 and hold_2 appear to be the same company: their music matches across calls.

## Decision 2026-12-16: alerts never wait for transcription
- Principle: missing the agent is the worst outcome, so ANY suspicion alerts at once.
- Transcript content is NOT used to raise, confirm or cancel an alert
  (we cannot know what an agent will say). Transcription is only for the periodic
  updates (queue position, menu options) and for logs.
- Transcription speed is therefore not on the critical path (~5 s per segment on CPU).
- First transcripts: both agents opened with "shalom ... from team ... how can I help";
  hold_1 at 0:02 is a recorded notice. In both holds the music was cut mid-track
  0.7-2.3 s before the agent spoke (2 of 2).

## Decision 2026-12-16: what happens on an alert
- Learning: call audible on the Mac. Learned: the system mutes it (tap mute, Mac volume untouched).
- Suspicion (new speech): alert the phone AND make the call audible on the Mac at once,
  play "hello?"; the user hears it and decides (agent -> move to iPhone).
- Back to waiting (muted again): automatically after 15 s with no new speech,
  or when the user says "not an agent". New speech keeps the call audible.
- holdtap switches mute live (SIGUSR1 audible, SIGUSR2 muted) by starting a new tap
  before stopping the old one, so the recording has no gap.

## MUSAN evaluation 2026-12-16 (logs/musan_eval.log)
- Through a simulated phone line: instrumental music 0/140 clips would trigger "new speech";
  music with vocals 14/58 (24%); our Hebrew call speech 7/7 caught (90% of windows).
- Kept SPEECH_PROB at 0.5: 0.7 cuts music false triggers ~30% but delayed the hold_2
  agent alert by 0.5 s.
- Known risk (false alarm, not a miss): a vocal hold song whose later parts were not yet
  heard when learning ended (songs repeat internally, so learning can end mid-song).

## Assumption (user's call, 2026-12-16)
- Agents do not start talking over the hold music; the music stops first (2 of 2 so far).
  Not handled: speech over known music would look "known". Revisit if collected holds
  ever show an agent over music.

## Phone app live (2026-12-17)
- Repo public: https://github.com/IdoTsadik/hold-assistant
- App (GitHub Pages, /docs): https://idotsadik.github.io/hold-assistant/app/
- iPhone: added to home screen, push subscribed, paired with the Mac,
  test notification received. Secrets stay in ~/.hold-assistant (not in git).
- To re-pair: tap "copy pairing code" on the phone, then on the Mac
  scripts/phone_setup.py pair "<code>".

## Next
1. Run scripts/mac_check.sh (build, stream smoke test, transcription speed).
2. Test route A for the probe with a friend on the line.
3. Live test of brain/replay.py on a real hold.
4. Transcript-based updates: queue position, menu options (numbers masked).
4. Play audio into the call (the "hello?" probe).
5. Notifications to the phone.

## Open questions
- Pressing menu keys while the call is on the Mac.
- What happens if the user does not take over within a few seconds.
- Detecting that the call dropped.
