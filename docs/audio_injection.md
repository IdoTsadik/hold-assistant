# Playing "hello?" / "just a second" into the call

The design needs the Mac to speak into the call: the "hello?" probe and the
"just a second, I'm here" message. Core Audio taps only read audio; they cannot
write into another app's microphone. So the audio has to reach the call's
microphone input. Two routes, cheapest first.

## Route A: through the air (no installation) — test first

The call on the Mac uses the Mac's built-in microphone. If the Mac plays the
recording on its own speakers, the microphone may pick it up and send it to the
other side.

Unknown that only a test can answer: calls run through Apple's voice processing
(echo cancellation). It removes the *call's own* audio from the microphone, but
it may also remove other audio the Mac plays. If it does, route A fails.

Interaction with the design:
- The capture tool's `--mute` silences the call on the speakers but not other
  apps, so the probe can still be played aloud.
- The Mac microphone must stay open (not muted in FaceTime), so room noise
  reaches the call during the hold. Acceptable for a first version.

Test (needs a second phone, e.g. a friend, so someone can listen):
1. Call the friend from the iPhone, move the call to the Mac.
2. Run: `say -v Carmit "הלו? שומעים אותי?"` (Carmit is the built-in Hebrew voice).
3. Ask the friend whether they heard it, how loud, and whether it was cut off.
4. Repeat with the capture tool running with `--mute`, to check muting does not
   change the result.

## Route B: a virtual microphone (needs installing an audio driver)

Install a free virtual audio device (e.g. BlackHole), select it as FaceTime's
microphone, and send both the real microphone and the probe audio into it.
Reliable and clean, but:
- installing a system audio driver needs an administrator password and a reboot;
- the real microphone must be mixed in, or the user is silent when taking over
  on the Mac (taking over on the iPhone is unaffected);
- it is an extra setup step for every user.

Not started: it changes the setup we agreed on, so it needs approval first.

## Decision rule
Route A if the friend hears the probe clearly in step 3. Otherwise route B,
after approval.
