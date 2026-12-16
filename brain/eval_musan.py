"""Measure the music / speech classifier on the MUSAN sample, through a simulated phone line.

    uv run python scripts/fetch_musan_sample.py      # once
    uv run python brain/eval_musan.py

Uses whatever part of the sample is on disk (e.g. music only), plus real Hebrew
speech from our own calls (labelled segments in data/labels.csv and the IVR
recordings call_*.wav).

What it reports, for each category (speech, music with vocals, instrumental
music, noise):
  * speech share   – share of non-silent 512 ms windows labelled speech
  * would trigger  – share of files with at least one run of >= 2 speech windows
                     (~1 s): the condition that raises "new speech" in the tracker
Then it tries other thresholds and shows the trade-off between catching speech
and mistaking music for speech.

Every clip first goes through a telephone channel simulation: 8 kHz,
300–3400 Hz band, 8-bit mu-law, back to 16 kHz. That is roughly what the
classifier hears on a real call.
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

from segmenter import SILENCE_DB, WINDOW, WINDOW_CHUNKS
from vad import CHUNK, SileroVAD

ROOT = Path(__file__).resolve().parent.parent / "data" / "musan_sample"
_BAND = butter(4, [300, 3400], btype="bandpass", fs=8000, output="sos")


def phone_line(audio: np.ndarray, rate: int) -> np.ndarray:
    x = resample_poly(audio, 8000, rate) if rate != 8000 else audio
    x = sosfilt(_BAND, x)
    x = np.clip(x / (np.max(np.abs(x)) + 1e-9) * 0.7, -1, 1)          # level like a call
    mu = 255.0
    encoded = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    encoded = np.round(encoded * 127) / 127                             # 8-bit
    decoded = np.sign(encoded) * ((1 + mu) ** np.abs(encoded) - 1) / mu
    return resample_poly(decoded, 16000, 8000).astype(np.float32)


def vocals_map(root: Path) -> dict[str, bool]:
    """MUSAN music ANNOTATIONS: '<file-id> <genre> <Y/N vocals> ...'."""
    result = {}
    for path in (root / "music").glob("ANNOTATIONS_*.txt"):
        for line in path.read_text(errors="ignore").splitlines():
            tokens = line.split()
            flags = [t for t in tokens[1:4] if t in ("Y", "N")]
            if tokens and flags:
                result[tokens[0]] = flags[0] == "Y"
    return result


def analyse(path: Path, vad: SileroVAD) -> tuple[np.ndarray, np.ndarray]:
    """Per window: (VAD probabilities of its 16 chunks, level in dB)."""
    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return analyse_audio(phone_line(audio, rate), vad)


def analyse_audio(x: np.ndarray, vad: SileroVAD) -> tuple[np.ndarray, np.ndarray]:
    """Same, for 16 kHz audio that already went through a real phone line."""
    vad.reset()
    count = len(x) // WINDOW
    probs = np.zeros((count, WINDOW_CHUNKS), dtype=np.float32)
    levels = np.zeros(count)
    for w in range(count):
        window = x[w * WINDOW:(w + 1) * WINDOW]
        levels[w] = 20 * np.log10(np.sqrt(np.mean(window ** 2)) + 1e-12)
        for c in range(WINDOW_CHUNKS):
            probs[w, c] = vad(window[c * CHUNK:(c + 1) * CHUNK])
    return probs, levels


def score(files, prob_t: float, frac_t: float) -> tuple[float, float]:
    windows_speech, windows_total, triggers = 0, 0, 0
    for probs, levels in files:
        loud = levels >= SILENCE_DB
        speech = ((probs > prob_t).mean(axis=1) >= frac_t) & loud
        windows_speech += int(speech.sum())
        windows_total += int(loud.sum())
        run = np.convolve(speech.astype(int), [1, 1], mode="valid")
        triggers += int((run >= 2).any())
    return windows_speech / max(windows_total, 1), triggers / max(len(files), 1)


RECORDINGS = Path(__file__).resolve().parent.parent / "recordings"
LABELS = Path(__file__).resolve().parent.parent / "data" / "labels.csv"


def our_speech(vad: SileroVAD) -> list:
    """Real Hebrew speech from our own calls: every labelled agent / recorded-message
    segment, plus the IVR menu recordings (call_*.wav, speech only)."""
    import csv

    from monitor import to_16k_mono

    clips = []
    if LABELS.exists():
        for row in csv.DictReader(LABELS.open()):
            if row["label"] not in ("agent", "recording") or not row["end_s"]:
                continue
            path = RECORDINGS / row["file"]
            if not path.exists():
                continue
            audio, rate = sf.read(path, dtype="float32")
            audio = to_16k_mono(audio, rate)
            clips.append(audio[int(float(row["start_s"]) * 16000): int(float(row["end_s"]) * 16000)])
    for path in sorted(RECORDINGS.glob("call_*.wav")):
        audio, rate = sf.read(path, dtype="float32")
        audio = to_16k_mono(audio, rate)
        if len(audio) and np.max(np.abs(audio)) > 0.01:
            clips.append(audio)
    return [analyse_audio(c, vad) for c in clips if len(c) >= WINDOW * 2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()

    vocals = vocals_map(args.root)
    groups: dict[str, list] = {"speech": [], "music + vocals": [], "music, instrumental": [],
                               "music, vocals unknown": [], "noise": []}
    vad = SileroVAD()
    for path in sorted(args.root.rglob("*.wav")):
        category = path.relative_to(args.root).parts[0]
        if category == "music":
            v = vocals.get(path.stem)
            key = "music, vocals unknown" if v is None else ("music + vocals" if v else "music, instrumental")
        else:
            key = category
        if key in groups:
            groups[key].append(analyse(path, vad))
    groups["speech: our calls (Hebrew)"] = our_speech(vad)
    groups = {k: v for k, v in groups.items() if v}

    from segmenter import SPEECH_FRACTION, SPEECH_PROB
    print(f"Current thresholds: speech prob > {SPEECH_PROB}, share of chunks >= {SPEECH_FRACTION}\n")
    print(f"{'category':30s} {'files':>5s} {'speech share':>13s} {'would trigger':>14s}")
    for name, files in groups.items():
        share, trig = score(files, SPEECH_PROB, SPEECH_FRACTION)
        print(f"{name:30s} {len(files):5d} {share:13.1%} {trig:14.1%}")

    music = [f for k, v in groups.items() if k.startswith("music") for f in v]
    speech = [f for k, v in groups.items() if k.startswith("speech") for f in v]
    if music and speech:
        print("\nThreshold trade-off (speech caught vs music mistaken for speech):")
        print(f"{'prob':>5s} {'share':>6s} {'speech windows caught':>22s} {'music files triggering':>23s}")
        for prob_t in (0.5, 0.6, 0.7, 0.8, 0.9):
            for frac_t in (0.5, 0.6, 0.75):
                caught, _ = score(speech, prob_t, frac_t)
                _, false_trig = score(music, prob_t, frac_t)
                print(f"{prob_t:5.1f} {frac_t:6.2f} {caught:22.1%} {false_trig:23.1%}")


if __name__ == "__main__":
    main()
