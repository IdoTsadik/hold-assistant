"""Record the two short phrases the Mac says into the call, in the user's own voice.

    uv run python scripts/record_voice.py            # records both, one after the other
    uv run python scripts/record_voice.py hello      # only "hello?"
    uv run python scripts/record_voice.py wait       # only "just a second, I'm here"

For each phrase: press Enter, say it, press Enter. It is trimmed, levelled and
played back so you can hear it. Saved in ~/.hold-assistant/voice/ (not in git).

  hello.wav  played into the call when a possible agent is detected
  wait.wav   played when you mark "live agent" (Enter in collect_hold.py), to
             hold the agent on the line while you move the call to the iPhone
"""

import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

VOICE_DIR = Path.home() / ".hold-assistant" / "voice"
PHRASES = {
    "hello": ("hello.wav", "הלו? כן?"),
    "wait": ("wait.wav", "שנייה, אני כאן, רק רגע"),
}
RATE = 48000


def record() -> np.ndarray:
    import sounddevice as sd

    frames = []
    stop = threading.Event()

    def callback(indata, _frames, _time, _status):
        frames.append(indata[:, 0].copy())

    input("  Press Enter, then speak...")
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", callback=callback):
        threading.Thread(target=lambda: (input("  Recording. Press Enter when done."), stop.set()),
                         daemon=True).start()
        stop.wait()
    return np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)


def tidy(audio: np.ndarray) -> np.ndarray:
    """Trim silence at both ends (keep 80 ms), level the peak to -3 dBFS, 10 ms fades."""
    if len(audio) == 0:
        return audio
    frame = int(RATE * 0.02)
    levels = np.array([np.sqrt(np.mean(audio[i:i + frame] ** 2) + 1e-12)
                       for i in range(0, len(audio) - frame + 1, frame)])
    loud = np.flatnonzero(levels > max(levels.max() * 0.08, 1e-3))
    if len(loud) == 0:
        return np.zeros(0, dtype=np.float32)
    pad = int(RATE * 0.08)
    start = max(0, loud[0] * frame - pad)
    end = min(len(audio), (loud[-1] + 1) * frame + pad)
    out = audio[start:end] / (np.max(np.abs(audio[start:end])) + 1e-9) * 0.707
    fade = int(RATE * 0.01)
    out[:fade] *= np.linspace(0, 1, fade)
    out[-fade:] *= np.linspace(1, 0, fade)
    return out.astype(np.float32)


def main() -> None:
    wanted = sys.argv[1:] or list(PHRASES)
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    for key in wanted:
        if key not in PHRASES:
            sys.exit(f"unknown phrase {key}; use: {', '.join(PHRASES)}")
        filename, suggestion = PHRASES[key]
        while True:
            print(f'\nRecording "{key}" - for example: {suggestion}')
            audio = tidy(record())
            if len(audio) < RATE * 0.3:
                print("  Too short or too quiet. Again.")
                continue
            path = VOICE_DIR / filename
            sf.write(path, audio, RATE)
            print(f"  Saved {len(audio) / RATE:.1f}s. Playing it back...")
            subprocess.run(["afplay", str(path)])
            if input("  Keep it? [Enter = yes, r = record again] ").strip().lower() != "r":
                break
    print(f"\nDone. Files in {VOICE_DIR}")


if __name__ == "__main__":
    main()
