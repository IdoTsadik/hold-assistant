"""Play the user's recorded phrases straight into the call, through a virtual microphone.

Playing through the Mac speakers does not work: the call's echo cancellation removes
it (tested 2026-12-17, the other side heard almost nothing). Instead the phrase is
written to the BlackHole virtual audio device, which is selected as the call's
microphone, so it reaches the other side at full level.

    uv run python brain/voice_out.py hello      # test: plays ~/.hold-assistant/voice/hello.wav
    uv run python brain/voice_out.py --list     # show audio devices
"""

import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf

VOICE_DIR = Path.home() / ".hold-assistant" / "voice"
DEVICE_HINT = "BlackHole"


def find_output(hint: str = DEVICE_HINT) -> int | None:
    import sounddevice as sd

    for index, device in enumerate(sd.query_devices()):
        if hint.lower() in device["name"].lower() and device["max_output_channels"] > 0:
            return index
    return None


def play(name: str, wait: bool = False) -> bool:
    """Play voice/<name>.wav into the virtual microphone. Returns False if it can't."""
    import sounddevice as sd
    from scipy.signal import resample_poly

    path = VOICE_DIR / f"{name}.wav"
    device = find_output()
    if not path.exists() or device is None:
        missing = path.name if not path.exists() else f"a '{DEVICE_HINT}' audio device"
        print(f"  (cannot play into the call: missing {missing})", flush=True)
        return False

    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    target = int(sd.query_devices(device)["default_samplerate"])
    if rate != target:
        g = gcd(rate, target)
        audio = resample_poly(audio, target // g, rate // g).astype(np.float32)
    channels = min(2, sd.query_devices(device)["max_output_channels"])
    frames = np.repeat(audio[:, None], channels, axis=1)
    sd.play(frames, samplerate=target, device=device)
    if wait:
        sd.wait()
    return True


def main() -> None:
    if "--list" in sys.argv:
        import sounddevice as sd
        print(sd.query_devices())
        return
    name = sys.argv[1] if len(sys.argv) > 1 else "hello"
    if play(name, wait=True):
        print(f"Played {name} into {DEVICE_HINT}.")


if __name__ == "__main__":
    main()
