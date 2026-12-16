"""Audio fingerprints: recognise audio that was already heard earlier in the call.

Hold queues replay the same recordings (music and announcements) over and over.
A replayed recording produces the same fingerprint bits each time, even through
a phone codec, while a live agent produces new ones. This works directly on the
audio, so it does not depend on transcription quality.

Method (Haitsma & Kalker, 2002, "A Highly Robust Audio Fingerprinting System"):
  * frames of 128 ms every 16 ms, 16 kHz mono
  * energy in 33 log-spaced bands between 300 and 3400 Hz (the telephone band)
  * 32 bits per frame: the sign of the energy difference between neighbouring
    bands, compared with the same difference in the previous frame
Two stretches of audio are the same recording when their bits mostly agree
(bit error rate well below 0.5, which is what unrelated audio gives).
"""

from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000
FRAME = 2048                      # 128 ms
HOP = 256                         # 16 ms
FRAMES_PER_SECOND = SAMPLE_RATE / HOP
BANDS = 33
LOW_HZ, HIGH_HZ = 300.0, 3400.0
SILENCE_DB = -50.0                # frames quieter than this are not fingerprinted

BLOCK_FRAMES = 128                # ~2 s: unit of matching
MATCH_BER = 0.38                  # bit error rate below this = same audio
                                  # (replays through the phone line measured 0.29-0.32;
                                  #  unrelated audio stays above 0.45)
MIN_LAG_SECONDS = 3.0             # ignore matches with (nearly) itself


def _band_edges() -> np.ndarray:
    edges_hz = np.geomspace(LOW_HZ, HIGH_HZ, BANDS + 1)
    return np.round(edges_hz / SAMPLE_RATE * FRAME).astype(int)


_EDGES = _band_edges()
_WINDOW = np.hanning(FRAME).astype(np.float32)


def band_energies(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (energies [frames x 33], frame level in dB [frames])."""
    if len(audio) < FRAME:
        return np.zeros((0, BANDS)), np.zeros(0)
    count = 1 + (len(audio) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(count)[:, None]
    frames = audio[idx] * _WINDOW
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    cumulative = np.concatenate([np.zeros((count, 1)), np.cumsum(power, axis=1)], axis=1)
    energies = cumulative[:, _EDGES[1:]] - cumulative[:, _EDGES[:-1]]
    rms = np.sqrt(np.mean(audio[idx] ** 2, axis=1)) + 1e-12
    return energies, 20 * np.log10(rms)


def bits_from_energies(energies: np.ndarray) -> np.ndarray:
    """32 sub-fingerprint bits per frame, packed into uint32. First frame has no
    predecessor, so the output has one frame fewer than the input."""
    diff = energies[:, :-1] - energies[:, 1:]          # frames x 32
    bits = (diff[1:] - diff[:-1]) > 0                  # frames-1 x 32
    weights = (1 << np.arange(32, dtype=np.uint64)).astype(np.uint64)
    return (bits.astype(np.uint64) * weights).sum(axis=1).astype(np.uint32)


_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def bit_errors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Number of differing bits per frame between two uint32 arrays."""
    x = np.bitwise_xor(a, b).view(np.uint8).reshape(-1, 4)
    return _POPCOUNT8[x].sum(axis=1)


@dataclass
class Match:
    query_start: float      # seconds into the call
    matched_start: float    # where the same audio was heard before
    ber: float              # bit error rate of the match (0 = identical)

    @property
    def lag(self) -> float:
        return self.query_start - self.matched_start


class FingerprintHistory:
    """Fingerprints of everything heard so far in the call.

    Feed audio in order with add(); ask whether a block that was just added
    was heard before with find().
    """

    def __init__(self):
        self.bits = np.zeros(0, dtype=np.uint32)
        self.loud = np.zeros(0, dtype=bool)
        self._tail = np.zeros(0, dtype=np.float32)
        self._previous_energy: np.ndarray | None = None

    @property
    def seconds(self) -> float:
        return len(self.bits) / FRAMES_PER_SECOND

    def add(self, audio: np.ndarray) -> None:
        """Append 16 kHz mono float32 audio, in any block size."""
        data = np.concatenate([self._tail, audio.astype(np.float32)])
        count = 0 if len(data) < FRAME else 1 + (len(data) - FRAME) // HOP
        if count == 0:
            self._tail = data
            return
        energies, level_db = band_energies(data[: (count - 1) * HOP + FRAME])
        self._tail = data[count * HOP:]

        if self._previous_energy is not None:
            energies_ext = np.vstack([self._previous_energy, energies])
            new_bits = bits_from_energies(energies_ext)
            new_loud = level_db > SILENCE_DB
        else:
            new_bits = bits_from_energies(energies)
            new_loud = (level_db > SILENCE_DB)[1:]
        self._previous_energy = energies[-1:]

        self.bits = np.concatenate([self.bits, new_bits])
        self.loud = np.concatenate([self.loud, new_loud])

    def find(self, start_seconds: float, seconds: float = BLOCK_FRAMES / FRAMES_PER_SECOND) -> Match | None:
        """Was the audio at [start, start+seconds) heard earlier in the call?

        Compares the block with every earlier position at once: bits are mapped
        to +1/-1 (silent frames to 0) and correlated with FFTs, which gives the
        number of agreeing bits for every offset. Replays through a phone line
        differ in ~30% of bits, so exact-hash lookup is not used.
        """
        q0 = int(round(start_seconds * FRAMES_PER_SECOND))
        q1 = min(len(self.bits), q0 + int(round(seconds * FRAMES_PER_SECOND)))
        n = q1 - q0
        min_lag = int(MIN_LAG_SECONDS * FRAMES_PER_SECOND)
        history_end = q0 - min_lag + n          # offsets h0 <= q0 - min_lag
        if n < BLOCK_FRAMES // 2 or history_end < n:
            return None
        loud_q = self.loud[q0:q1]
        if loud_q.mean() < 0.5:
            return None                         # mostly silence: nothing to match

        query = _signs(self.bits[q0:q1]) * loud_q[:, None]
        history = _signs(self.bits[:history_end]) * self.loud[:history_end, None]

        size = 1 << int(np.ceil(np.log2(history_end + n)))
        spec_h = np.fft.rfft(history, size, axis=0)
        spec_q = np.fft.rfft(query[::-1], size, axis=0)
        agree = np.fft.irfft(spec_h * spec_q, size, axis=0).sum(axis=1)
        loud_h = np.fft.rfft(self.loud[:history_end].astype(float), size)
        overlap = np.fft.irfft(loud_h * np.fft.rfft(loud_q[::-1].astype(float), size), size)

        # position k = h0 + n - 1 corresponds to the block starting at h0
        h0s = np.arange(0, history_end - n + 1)
        k = h0s + n - 1
        counted = np.maximum(overlap[k], 1.0) * 32
        ber = (counted - agree[k]) / (2 * counted)
        ber[overlap[k] < 0.5 * loud_q.sum()] = 1.0   # too little audible overlap
        best = int(np.argmin(ber))
        if ber[best] > MATCH_BER:
            return None
        return Match(q0 / FRAMES_PER_SECOND, h0s[best] / FRAMES_PER_SECOND, float(ber[best]))


def _signs(bits: np.ndarray) -> np.ndarray:
    """uint32 sub-fingerprints -> frames x 32 matrix of +1/-1."""
    unpacked = np.unpackbits(bits.astype("<u4").view(np.uint8).reshape(-1, 4), axis=1)
    return unpacked.astype(np.float32) * 2 - 1
