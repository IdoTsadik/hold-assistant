"""Hold tracker: the state of the call, from the audio alone.

Combines the segmenter (silence / speech / music) with the fingerprint history
(heard before or new) and turns them into events:

  learning        the user is still listening; new audio is added to memory
  learned         the hold loop has been heard: everything now repeats
  unknown_speech  after learning, speech that was never heard before
                  (a possible live agent: alert the user, send the "hello?" probe)
  new_recording   before learning, speech heard for the first time (just logged)
  call_left_mac   the tap delivers exact digital zeros: the call moved to the
                  iPhone or ended, so stop listening
  back_to_waiting after an alert, RETURN_SECONDS passed with no new speech
                  (only music, known recordings or silence): mute again and keep
                  waiting. resume_waiting() does the same when the user asks.

What the controller does with these (scripts/collect_hold.py):
  learned        -> mute the call on the Mac (the user may stop listening)
  unknown_speech -> alert the phone, make the call audible on the Mac, play "hello?"
  back_to_waiting-> mute again

Learning ends when BOTH hold:
  * at least MIN_LEARNING_SECONDS have passed (the user listens meanwhile), and
  * over the last CONFIRM_SECONDS of non-silent audio, at least
    CONFIRM_KNOWN_SHARE was already heard before.
This does not need the exact loop length, and it copes with music that repeats
inside itself. A message played only every few minutes may still be unknown
after learning; the "hello?" probe handles that case.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from fingerprint import BLOCK_FRAMES, FRAMES_PER_SECOND, FingerprintHistory, Match
from segmenter import SILENCE, SOUND, SPEECH, WINDOW_SECONDS, Segmenter

MIN_LEARNING_SECONDS = 120.0
CONFIRM_SECONDS = 20.0
CONFIRM_KNOWN_SHARE = 0.9
UNKNOWN_SPEECH_WINDOWS = 2          # ~1 s of new speech before alerting
RETURN_SECONDS = 15.0               # after an alert: this long with no new speech -> back to waiting
DIGITAL_ZERO_SECONDS = 1.0
BLOCK_SECONDS = BLOCK_FRAMES / FRAMES_PER_SECOND   # ~2 s compared at a time


@dataclass
class WindowInfo:
    start: float
    label: str                  # silence / speech / sound
    known: bool | None          # None: silence or not enough audio to compare
    match: Match | None


@dataclass
class Event:
    time: float
    kind: str
    detail: str = ""


class HoldTracker:
    def __init__(self, min_learning_seconds: float = MIN_LEARNING_SECONDS):
        self.segmenter = Segmenter()
        self.history = FingerprintHistory()
        self.min_learning = min_learning_seconds
        self.learned_at: float | None = None
        self.windows: list[WindowInfo] = []
        self.recent = deque()                      # (time, known) for non-silent windows
        self.unknown_speech_run = 0
        self.alerted_in_run = False
        self.new_recording_run = 0
        self.zero_run = 0.0
        self.left_mac = False
        self.position = 0.0
        self.alert_active = False
        self.last_new_speech = 0.0

    @property
    def learned(self) -> bool:
        return self.learned_at is not None

    def resume_waiting(self) -> Event | None:
        """The user says it was not an agent: mute again and keep waiting."""
        if not self.alert_active:
            return None
        self.alert_active = False
        return Event(self.position, "back_to_waiting", "by the user")

    def feed(self, audio: np.ndarray) -> list[Event]:
        """Feed 16 kHz mono float32 audio, in any block size."""
        events: list[Event] = []
        self._check_digital_zero(audio, events)
        self.history.add(audio)
        self.segmenter.feed(audio)                  # updates segmenter.labels
        # one WindowInfo per completed 512 ms segmenter window
        while len(self.windows) < len(self.segmenter.labels):
            index = len(self.windows)
            start = index * WINDOW_SECONDS
            label = self._label_at(index)
            self.windows.append(self._evaluate(start, label))
            events.extend(self._update(self.windows[-1]))
        self.position += len(audio) / 16000
        return events

    # ---- internals -------------------------------------------------------

    def _label_at(self, index: int) -> str:
        return self.segmenter.labels[index]

    def _evaluate(self, start: float, label: str) -> WindowInfo:
        if label == SILENCE:
            return WindowInfo(start, label, None, None)
        end = start + WINDOW_SECONDS
        block_start = max(0.0, end - BLOCK_SECONDS)
        if end - block_start < BLOCK_SECONDS * 0.75:
            return WindowInfo(start, label, None, None)
        match = self.history.find(block_start, BLOCK_SECONDS)
        return WindowInfo(start, label, match is not None, match)

    def _update(self, w: WindowInfo) -> list[Event]:
        events: list[Event] = []
        t = w.start + WINDOW_SECONDS
        if w.known is not None:
            self.recent.append((t, w.known))
        while self.recent and self.recent[0][0] < t - CONFIRM_SECONDS:
            self.recent.popleft()

        if not self.learned:
            if w.label == SPEECH and w.known is False:
                self.new_recording_run += 1
                if self.new_recording_run == UNKNOWN_SPEECH_WINDOWS:
                    events.append(Event(t, "new_recording", "speech heard for the first time"))
            else:
                self.new_recording_run = 0
            covered = self.recent and (t - self.recent[0][0]) >= CONFIRM_SECONDS * 0.9
            if t >= self.min_learning and covered:
                share = np.mean([k for _, k in self.recent])
                if share >= CONFIRM_KNOWN_SHARE:
                    self.learned_at = t
                    events.append(Event(t, "learned", f"{share:.0%} of the last {CONFIRM_SECONDS:.0f}s was heard before"))
            return events

        if w.label == SPEECH and w.known is False:
            self.unknown_speech_run += 1
            self.last_new_speech = t
            if self.unknown_speech_run >= UNKNOWN_SPEECH_WINDOWS and not self.alerted_in_run:
                self.alerted_in_run = True
                if not self.alert_active:
                    self.alert_active = True
                    events.append(Event(t, "unknown_speech", "possible live agent"))
        elif w.label != SILENCE:
            self.unknown_speech_run = 0
            self.alerted_in_run = False

        if self.alert_active and t - self.last_new_speech >= RETURN_SECONDS:
            self.alert_active = False
            events.append(Event(t, "back_to_waiting", f"no new speech for {RETURN_SECONDS:.0f}s"))
        return events

    def _check_digital_zero(self, audio: np.ndarray, events: list[Event]) -> None:
        if len(audio) and not np.any(audio):
            self.zero_run += len(audio) / 16000
            if self.zero_run >= DIGITAL_ZERO_SECONDS and not self.left_mac:
                self.left_mac = True
                events.append(Event(self.position + len(audio) / 16000, "call_left_mac",
                                    "no audio at all: moved to the iPhone or ended"))
        elif len(audio):
            self.zero_run = 0.0
            self.left_mac = False
