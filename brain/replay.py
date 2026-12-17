"""Run the hold tracker and print its events with timestamps.

From a recording:
    uv run python brain/replay.py recordings/hold_2.wav
    uv run python brain/replay.py recordings/hold_2.wav --learn 60

Live, during a call (run from the project folder):
    capture/holdtap --pid $(pgrep avconferenced) --mute --stream | uv run python brain/replay.py
"""

import argparse
import time

import soundfile as sf

from hold_tracker import HoldTracker
from monitor import blocks_from_stdin, clock, to_16k_mono

LABELS = {
    "new_recording": "new recording (learning)",
    "hold_started": "hold started (menu over)",
    "learned": "LEARNED - user may stop listening",
    "unknown_speech": "ALERT: unknown speech - possible agent",
    "call_left_mac": "call left the Mac",
    "back_to_waiting": "back to waiting (muted again)",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("wav", nargs="?", help="WAV file; omit to read live PCM from stdin")
    parser.add_argument("--learn", type=float, default=90.0, help="minimum learning seconds after the hold starts")
    args = parser.parse_args()

    tracker = HoldTracker(min_learning_seconds=args.learn)

    def report(events):
        for event in events:
            print(f"{clock(event.time)}  {LABELS.get(event.kind, event.kind):42s} {event.detail}", flush=True)

    if args.wav is None:
        print("Listening... (Ctrl+C to stop)", flush=True)
        try:
            for block in blocks_from_stdin():
                report(tracker.feed(block))
        except KeyboardInterrupt:
            pass
        return

    audio, rate = sf.read(args.wav, dtype="float32")
    audio = to_16k_mono(audio, rate)
    started = time.perf_counter()
    step = 1600                                   # 100 ms blocks, as in live use
    for i in range(0, len(audio), step):
        report(tracker.feed(audio[i:i + step]))
    elapsed = time.perf_counter() - started
    seconds = len(audio) / 16000
    print(f"\nProcessed {seconds:.0f}s of audio in {elapsed:.1f}s ({seconds / elapsed:.0f}x real time)")


if __name__ == "__main__":
    main()
