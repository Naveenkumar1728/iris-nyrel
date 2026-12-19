"""Voice activity: a CONTINUOUS speech probability per 32 ms, for barge-in detection (§16).

**Silero VAD, through onnxruntime -- not through its pip package.** §17 needs a graded signal,
which rules out WebRTC VAD's boolean. Silero's model outputs a probability. Its pip package
requires torchaudio, and the only torchaudio on PyPI (2.11) would have been installed beside
this venv's torch 2.13 with nothing tying the two together -- torchaudio's binary is built for
one torch release -- so the model file itself is used instead: `silero_vad.onnx` (MIT, Silero
Team, from the silero-vad 6.2.1 wheel), run by onnxruntime (MIT). Its SHA-256 is checked at
load, so a different file is refused rather than trusted.

**Fed exactly as Silero's own wrapper feeds it.** 512 samples at 16 kHz per call, with the last
64 samples of the previous chunk prepended as context, and the recurrent state carried from call
to call. `Decimator` brings device audio from 48 kHz to 16 kHz with a filter whose state is
carried across blocks, so audio decimated block by block equals the same audio decimated whole.

**What this does NOT do: decide.** It returns probabilities. Turning them into an abort is a
continuous-to-discrete step -- an abort cannot be half-taken -- and §16 specifies it as a
threshold held for a minimum duration. That rule is not built here: it is flagged for a ruling,
because CLAUDE.md requires a snap from a continuous value to a discrete one to be raised rather
than quietly written.
"""

from __future__ import annotations

import hashlib
import math
import pathlib

import numpy as np

from nyrel import config


class VADError(RuntimeError):
    """The VAD model or its output was not what it must be."""


class Decimator:
    """Integer-factor downsampling with a stateful anti-aliasing filter."""

    def __init__(self, factor: int = 3, taps: int = 97):
        from scipy.signal import firwin
        self.factor = factor
        # Cutoff at 90% of the new Nyquist frequency; 97 taps. Filter design parameters of the
        # resampler, in the same category as a frame length -- nothing routes on them.
        self.coefficients = firwin(taps, 0.9 / factor)
        self.state = np.zeros(taps - 1)
        self.phase = 0

    def __call__(self, block: np.ndarray) -> np.ndarray:
        from scipy.signal import lfilter
        x = np.asarray(block, dtype=np.float64)
        if x.ndim == 2:
            x = x.mean(axis=1)
        y, self.state = lfilter(self.coefficients, 1.0, x, zi=self.state)
        out = y[self.phase::self.factor]
        self.phase = (self.phase - len(x)) % self.factor
        return out.astype(np.float32)


class SileroVAD:
    CHUNK = config.VAD_CHUNK_SAMPLES
    CONTEXT = config.VAD_CONTEXT_SAMPLES

    def __init__(self, path: str | pathlib.Path | None = None):
        model = pathlib.Path(path or config.VAD_MODEL_PATH)
        if not model.exists():
            raise VADError(f"no VAD model at {model}")
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        if digest != config.VAD_MODEL_SHA256:
            raise VADError(f"{model} has SHA-256 {digest}, expected {config.VAD_MODEL_SHA256}; refusing an unknown model")
        # Imported only once the file is known to be the right one.
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1       # one small model on a real-time path: no thread pool
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        self._rate = np.array(config.STT_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.CONTEXT, dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)

    def process(self, samples_16k: np.ndarray) -> list[float]:
        """Feed 16 kHz mono audio; returns one speech probability per complete 512-sample chunk."""
        x = np.asarray(samples_16k, dtype=np.float32)
        if not np.all(np.isfinite(x)):
            raise VADError("non-finite audio")
        buffered = np.concatenate([self._pending, x])
        probabilities = []
        whole = len(buffered) // self.CHUNK
        for k in range(whole):
            chunk = buffered[k * self.CHUNK:(k + 1) * self.CHUNK]
            window = np.concatenate([self._context, chunk])[None, :]
            out, self._state = self._session.run(None, {"input": window, "state": self._state, "sr": self._rate})
            p = float(out[0, 0])
            if not math.isfinite(p) or not 0.0 <= p <= 1.0:
                raise VADError(f"speech probability {p} outside [0, 1]; refused, not clamped")
            probabilities.append(p)
            self._context = chunk[-self.CONTEXT:]
        self._pending = buffered[whole * self.CHUNK:]
        return probabilities
