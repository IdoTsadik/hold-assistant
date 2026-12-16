"""Voice activity detection with the Silero VAD model (ONNX, MIT license).

Works on 16 kHz mono float32 audio in chunks of exactly 512 samples (32 ms)
and returns, for each chunk, the probability that it contains speech.
The model keeps an internal state, so chunks must be fed in order.
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16000
CHUNK = 512          # samples per model call (32 ms at 16 kHz)
CONTEXT = 64         # samples carried over from the previous chunk

MODEL_PATH = Path(__file__).parent / "models" / "silero_vad.onnx"


class SileroVAD:
    def __init__(self, model_path: Path = MODEL_PATH):
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, CONTEXT), dtype=np.float32)

    def __call__(self, chunk: np.ndarray) -> float:
        if chunk.shape != (CHUNK,):
            raise ValueError(f"expected {CHUNK} samples, got {chunk.shape}")
        x = np.concatenate([self.context, chunk.astype(np.float32)[None, :]], axis=1)
        out, self.state = self.session.run(
            None,
            {"input": x, "state": self.state, "sr": np.array(SAMPLE_RATE, dtype=np.int64)},
        )
        self.context = x[:, -CONTEXT:]
        return float(out[0, 0])
