"""Live monitor: prints silence / speech / sound segments as they happen.

Two input modes:

  Run from the project folder (hold-assistant).

  Live, from the capture tool (16 kHz mono 16-bit PCM on stdin):
      capture/holdtap --pid $(pgrep avconferenced) --mute --stream | uv run python brain/monitor.py

  From a recording (any WAV); add --realtime to play it at real speed:
      uv run python brain/monitor.py recordings/call_20261214_231959.wav
"""

import argparse
import sys
import time
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from segmenter import SOUND, SPEECH, SILENCE, Segmenter
from vad import SAMPLE_RATE

BLOCK_SECONDS = 0.1
NAMES = {SILENCE: "silence", SPEECH: "SPEECH ", SOUND: "music  "}


def clock(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def to_16k_mono(audio: np.ndarray, rate: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        g = gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, rate // g)
    return audio.astype(np.float32)


def blocks_from_wav(path: str, realtime: bool):
    audio, rate = sf.read(path, dtype="float32")
    audio = to_16k_mono(audio, rate)
    step = int(SAMPLE_RATE * BLOCK_SECONDS)
    for i in range(0, len(audio), step):
        if realtime:
            time.sleep(BLOCK_SECONDS)
        yield audio[i:i + step]


def blocks_from_stdin():
    step_bytes = int(SAMPLE_RATE * BLOCK_SECONDS) * 2
    stream = sys.stdin.buffer
    while True:
        data = stream.read(step_bytes)
        if not data:
            return
        if len(data) % 2:
            data = data[:-1]
        yield np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def report(events, started: float | None) -> None:
    for kind, segment, window in events:
        if kind == "end":
            print(f"          ({segment.duration:.1f}s)")
        else:
            lag = ""
            if started is not None:
                lag = f"   [reported {time.monotonic() - started - segment.start:.1f}s after it began]"
            detail = f"level {window.level_db:5.1f} dB, speech {window.speech_fraction:.0%}"
            print(f"{clock(segment.start)}  {NAMES[segment.label]}  {detail}{lag}", end="", flush=True)
            print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("wav", nargs="?", help="WAV file; omit to read live PCM from stdin")
    parser.add_argument("--realtime", action="store_true", help="feed the WAV at real speed")
    args = parser.parse_args()

    live = args.wav is None
    source = blocks_from_stdin() if live else blocks_from_wav(args.wav, args.realtime)
    segmenter = Segmenter()
    started = time.monotonic() if (live or args.realtime) else None
    totals = {SILENCE: 0.0, SPEECH: 0.0, SOUND: 0.0}

    try:
        for block in source:
            events = segmenter.feed(block)
            for kind, seg, _ in events:
                if kind == "end":
                    totals[seg.label] += seg.duration
            report(events, started)
    except KeyboardInterrupt:
        pass

    for kind, seg, _ in segmenter.finish():
        totals[seg.label] += seg.duration
    print(f"          ({segmenter.current.duration:.1f}s)" if segmenter.current else "")
    print("Total: " + ", ".join(f"{NAMES[k].strip()} {v:.1f}s" for k, v in totals.items()))


if __name__ == "__main__":
    main()
