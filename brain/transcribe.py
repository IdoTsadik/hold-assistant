"""Hebrew transcription with ivrit.ai's Whisper model (faster-whisper / CTranslate2).

Model: ivrit-ai/whisper-large-v3-turbo-ct2 (Apache-2.0), a Hebrew fine-tune of
Whisper large-v3-turbo. About 1.6 GB, downloaded once from Hugging Face on
first use and cached in ~/.cache/huggingface.

Transcription is NOT on the critical path for detecting an agent: the
fingerprints decide "heard before or new" in about a second. Transcripts are
used for the periodic updates (queue position, menu options) and to describe
what was said.

Test on a recording (transcribes every speech segment and times it):
    uv run python brain/transcribe.py recordings/hold_2.wav
"""

import argparse
import time

import numpy as np

MODEL_ID = "ivrit-ai/whisper-large-v3-turbo-ct2"
SAMPLE_RATE = 16000


class HebrewTranscriber:
    def __init__(self, model_id: str = MODEL_ID, device: str = "auto"):
        from faster_whisper import WhisperModel   # imported lazily: heavy

        # Apple GPU (MPS) when available: CTranslate2 reports it as often 2x+
        # faster than CPU on Apple Silicon. Falls back to CPU int8.
        attempts = [("mps", "float16"), ("cpu", "int8")] if device == "auto" else [(device, "default")]
        error = None
        for dev, compute in attempts:
            try:
                self.model = WhisperModel(model_id, device=dev, compute_type=compute)
                self.device = dev
                return
            except Exception as e:   # backend not available on this machine
                error = e
        raise RuntimeError(f"could not load {model_id}: {error}")

    def __call__(self, audio: np.ndarray) -> str:
        """16 kHz mono float32 audio -> Hebrew text."""
        segments, _ = self.model.transcribe(
            audio.astype(np.float32),
            language="he",
            beam_size=1,
            vad_filter=False,                    # we already cut speech segments
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return " ".join(s.text.strip() for s in segments).strip()


def main() -> None:
    import soundfile as sf

    from monitor import clock, to_16k_mono
    from segmenter import SPEECH, Segmenter

    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument("--device", default="auto", help="auto (try Apple GPU, else CPU), mps or cpu")
    args = parser.parse_args()

    audio, rate = sf.read(args.wav, dtype="float32")
    audio = to_16k_mono(audio, rate)

    print("Loading model (first run downloads ~1.6 GB)...", flush=True)
    started = time.perf_counter()
    transcriber = HebrewTranscriber(device=args.device)
    print(f"Model ready on {transcriber.device} in {time.perf_counter() - started:.1f}s\n", flush=True)

    segmenter = Segmenter()
    speech = []
    for i in range(0, len(audio), 1600):
        for kind, segment, _ in segmenter.feed(audio[i:i + 1600]):
            if kind == "end" and segment.label == SPEECH:
                speech.append(segment)
    for kind, segment, _ in segmenter.finish():
        if segment.label == SPEECH:
            speech.append(segment)

    if not speech:
        print("No speech segments found.")
        return
    for segment in speech:
        piece = audio[int(segment.start * SAMPLE_RATE): int(segment.end * SAMPLE_RATE)]
        t0 = time.perf_counter()
        text = transcriber(piece)
        took = time.perf_counter() - t0
        print(f"{clock(segment.start)}  ({segment.duration:4.1f}s audio, {took:4.1f}s to transcribe)  {text}", flush=True)


if __name__ == "__main__":
    main()
