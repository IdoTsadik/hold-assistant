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

## Next
1. Python environment (Python 3.12, not 3.14).
2. Segment recordings into music / speech / silence.
3. Hebrew transcription, repetition detection, loop detection.
4. Play audio into the call (the "hello?" probe).
5. Notifications to the phone.

## Open questions
- Pressing menu keys while the call is on the Mac.
- What happens if the user does not take over within a few seconds.
- Detecting that the call dropped.
