"""Download a small sample of the MUSAN corpus (music / speech / noise, CC license).

MUSAN is one ~11 GB tar.gz. This script streams it and keeps only the first
QUOTA files of each category (first 30 s of each, 16 kHz mono WAV), then stops
reading. Depending on where those files sit in the archive it may stream a few
GB before it is done; the result on disk is ~150 MB.

    uv run python scripts/fetch_musan_sample.py

Output: data/musan_sample/{music,speech,noise}/..., plus the music ANNOTATIONS
files (they say which music tracks have vocals).

MUSAN: Snyder, Chen, Povey (2015), https://www.openslr.org/17/
"""

import io
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

import soundfile as sf

URL = os.environ.get("MUSAN_URL", "https://www.openslr.org/resources/17/musan.tar.gz")
OUT = Path(__file__).resolve().parent.parent / "data" / "musan_sample"
QUOTA = {"music": 200, "speech": 150, "noise": 60}
PER_SOURCE = {"music": 50, "speech": 75, "noise": 30}   # spread over MUSAN's sub-sources
SECONDS = 30


def main() -> None:
    counts = {k: 0 for k in QUOTA}
    for k in QUOTA:
        (OUT / k).mkdir(parents=True, exist_ok=True)
        counts[k] = len(list((OUT / k).rglob("*.wav")))
    if all(counts[k] >= QUOTA[k] for k in QUOTA):
        print("Sample already complete:", counts)
        return

    print(f"Streaming {URL} (stops as soon as the sample is complete)")
    per_source: dict[tuple[str, str], int] = {}
    music_sources: set[str] = set()
    annotations: set[str] = {p.stem.removeprefix("ANNOTATIONS_") for p in (OUT / "music").glob("ANNOTATIONS_*.txt")}

    def complete() -> bool:
        quotas_full = all(counts[k] >= QUOTA[k] for k in QUOTA)
        return quotas_full and music_sources <= annotations

    with urllib.request.urlopen(URL) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as tar:
            for member in tar:
                parts = Path(member.name).parts          # musan/<category>/<source>/<file>
                if len(parts) < 4 or parts[1] not in QUOTA or not member.isfile():
                    continue
                category, source, name = parts[1], parts[2], parts[-1]
                if name == "ANNOTATIONS":
                    (OUT / category / f"ANNOTATIONS_{source}.txt").write_bytes(tar.extractfile(member).read())
                    annotations.add(source)
                elif name.endswith(".wav") and counts[category] < QUOTA[category] \
                        and per_source.get((category, source), 0) < PER_SOURCE[category]:
                    data = tar.extractfile(member).read()
                    audio, rate = sf.read(io.BytesIO(data), dtype="float32")
                    if audio.ndim > 1:
                        audio = audio.mean(axis=1)
                    target = OUT / category / source / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(target, audio[: rate * SECONDS], rate)
                    counts[category] += 1
                    per_source[(category, source)] = per_source.get((category, source), 0) + 1
                    if category == "music":
                        music_sources.add(source)
                    if sum(counts.values()) % 20 == 0:
                        print(f"  {counts}", flush=True)
                if complete():
                    break
    print("Done:", counts)
    if not all(counts[k] >= QUOTA[k] for k in QUOTA):
        print("Note: the archive ended before every quota was filled.", file=sys.stderr)


if __name__ == "__main__":
    main()
