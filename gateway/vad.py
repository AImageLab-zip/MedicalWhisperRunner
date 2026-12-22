"""Voice activity detection: Silero VAD 6.2 (MIT, silero_vad.LICENSE), 32 ms at a time."""
from pathlib import Path

import numpy as np
import onnxruntime

FRAME, CONTEXT, RATE = 512, 64, 16_000
_session = None


def model() -> onnxruntime.InferenceSession:
    global _session
    if _session is None:
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = options.intra_op_num_threads = 1
        _session = onnxruntime.InferenceSession(str(Path(__file__).with_name("silero_vad.onnx")), options,
                                                providers=["CPUExecutionProvider"])
    return _session


class Voice:
    """The probability of speech in each 32 ms of one stream."""

    def __init__(self) -> None:
        self.state = np.zeros((2, 1, 128), np.float32)
        self.context = np.zeros(CONTEXT, np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        samples = np.concatenate([self.context, frame.astype(np.float32) / 32768])
        self.context = samples[-CONTEXT:]
        out, self.state = model().run(None, {"input": samples[None], "state": self.state,
                                             "sr": np.array(RATE, np.int64)})
        return float(out[0, 0])
