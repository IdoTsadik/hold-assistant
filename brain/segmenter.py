"""Split a live audio stream into silence / speech / sound segments.

"sound" means non-silent audio that is not speech, which on hold is almost
always music. Music with singing may be labelled speech at this stage; that is
fine, because the hold loop repeats and the catalog (next step) learns it.

Audio is fed in any block size; it is processed in 512 ms windows
(16 VAD chunks). A new state is reported only after it holds for
MIN_WINDOWS windows in a row, so short blips do not flip the state.
"""

from dataclasses import dataclass, field

import numpy as np

from vad import CHUNK, SAMPLE_RATE, SileroVAD

WINDOW_CHUNKS = 16                       # 16 x 32 ms = 512 ms
WINDOW = CHUNK * WINDOW_CHUNKS
WINDOW_SECONDS = WINDOW / SAMPLE_RATE

SILENCE_DB = -45.0       # below this level the window is silence
SPEECH_FRACTION = 0.5    # share of VAD chunks above SPEECH_PROB to call it speech
SPEECH_PROB = 0.5        # 0.7 would cut music false triggers ~30% (eval_musan.py) but
                         # delays the agent alert ~0.5 s; kept at 0.5: never miss the agent
MIN_WINDOWS = 2          # windows a new state must hold before it is reported

SILENCE, SPEECH, SOUND = "silence", "speech", "sound"


@dataclass
class Window:
    start: float
    level_db: float
    speech_fraction: float
    label: str


@dataclass
class Segment:
    label: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Segmenter:
    vad: SileroVAD = field(default_factory=SileroVAD)
    buffer: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    position: float = 0.0                 # seconds processed so far
    current: Segment | None = None
    candidate: str | None = None
    candidate_start: float = 0.0
    candidate_count: int = 0
    labels: list[str] = field(default_factory=list)   # raw label of every window

    def feed(self, audio: np.ndarray) -> list[tuple[str, Segment, Window | None]]:
        """Feed 16 kHz mono float32 audio. Returns events:
        ("start", segment, window) when a new segment starts,
        ("end", segment, None) when the previous one ends."""
        self.buffer = np.concatenate([self.buffer, audio.astype(np.float32)])
        events = []
        while len(self.buffer) >= WINDOW:
            window_audio, self.buffer = self.buffer[:WINDOW], self.buffer[WINDOW:]
            window = self._classify(window_audio)
            self.labels.append(window.label)
            events.extend(self._update(window))
            self.position += WINDOW_SECONDS
        return events

    def finish(self) -> list[tuple[str, Segment, Window | None]]:
        if self.current is None:
            return []
        self.current.end = self.position
        return [("end", self.current, None)]

    def _classify(self, audio: np.ndarray) -> Window:
        rms = float(np.sqrt(np.mean(audio ** 2)) + 1e-12)
        level_db = 20 * np.log10(rms)
        probs = [self.vad(audio[i:i + CHUNK]) for i in range(0, WINDOW, CHUNK)]
        fraction = float(np.mean(np.array(probs) > SPEECH_PROB))
        if level_db < SILENCE_DB:
            label = SILENCE
        elif fraction >= SPEECH_FRACTION:
            label = SPEECH
        else:
            label = SOUND
        return Window(self.position, level_db, fraction, label)

    def _update(self, window: Window) -> list:
        events = []
        if self.current is None:
            self.current = Segment(window.label, window.start, window.start + WINDOW_SECONDS)
            return [("start", self.current, window)]

        if window.label == self.current.label:
            self.candidate, self.candidate_count = None, 0
            self.current.end = window.start + WINDOW_SECONDS
            return events

        if window.label != self.candidate:
            self.candidate, self.candidate_start, self.candidate_count = window.label, window.start, 0
        self.candidate_count += 1

        if self.candidate_count >= MIN_WINDOWS:
            self.current.end = self.candidate_start
            events.append(("end", self.current, None))
            self.current = Segment(window.label, self.candidate_start, window.start + WINDOW_SECONDS)
            events.append(("start", self.current, window))
            self.candidate, self.candidate_count = None, 0
        return events
