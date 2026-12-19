"""The system's side of the STT seam: format conversion, validation, and refusal counting.

`Hearing` wraps any `Transcriber`. It converts device audio to the engine's rate, calls the
engine, validates the result, and counts every refusal by kind -- the same pattern as
the reasoner's refusals (`TurnReasoner.refusals_by_kind`): a refusal is a real event about the listening, and
raising alone would let a caller that continues past it make it invisible.
"""

from __future__ import annotations

from math import gcd

import numpy as np

from nyrel import config
from nyrel.stt.transcript import Transcriber, Transcript, TranscriptError, validate


def to_engine_rate(audio: np.ndarray, rate: int, engine_rate: int = config.STT_RATE) -> np.ndarray:
    """Device audio (frames x channels, or mono) -> float32 mono at the engine's rate."""
    from scipy.signal import resample_poly

    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if x.ndim != 1:
        raise TranscriptError(f"audio must be mono or (frames, channels), got shape {np.shape(audio)}")
    if not np.all(np.isfinite(x)):
        raise TranscriptError("non-finite audio samples")
    if len(x) and float(np.max(np.abs(x))) > 1.0:
        raise TranscriptError("audio beyond full scale; refusing rather than clipping it")
    if rate != engine_rate:
        g = gcd(int(rate), engine_rate)
        x = resample_poly(x, engine_rate // g, int(rate) // g)
    return x.astype(np.float32)


class Hearing:
    def __init__(self, transcriber: Transcriber):
        if not transcriber.word_confidence:
            raise TranscriptError(
                f"{type(transcriber).__name__} supplies no per-word confidence; §17 requires a graded "
                f"signal and nothing here may invent one")
        self.transcriber = transcriber
        self._refusals: dict[str, int] = {}

    @property
    def refusals(self) -> int:
        return sum(self._refusals.values())

    @property
    def refusals_by_kind(self) -> dict[str, int]:
        return dict(self._refusals)

    def hear(self, audio: np.ndarray, rate: int) -> Transcript:
        samples = to_engine_rate(audio, rate)
        transcript = self.transcriber.transcribe(samples, config.STT_RATE)
        try:
            return validate(transcript)
        except TranscriptError as error:
            message = str(error)
            kind = ("empty" if "no text" in message else
                    "non_speech" if "no spoken word" in message else
                    "confidence" if "confidence" in message else
                    "misaligned")
            self._refusals[kind] = self._refusals.get(kind, 0) + 1
            raise
