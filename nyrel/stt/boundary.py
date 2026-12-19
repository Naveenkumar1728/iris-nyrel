"""His start and end of speaking, from the continuous VAD probability (LISTEN-B, 2026-10-21).

**A structurally unavoidable boundary, said so.** A turn is handed to her or it is not, and her
voice is interrupted or it is not: both are discrete, and the evidence for them is a continuous
probability (`nyrel.stt.vad`). CLAUDE.md asks that a snap from continuous to discrete be raised,
not written quietly; this one was raised and ruled (the lead: "provisional threshold, then
derive from measured VAD data"; the planning session's LISTEN-B). The probabilities are never
snapped anywhere else: this module only reads them.

**The rule** (§16: "a speech-likelihood crossing a threshold for a minimum duration"):

* he has STARTED speaking once the probability has stayed at or above the start level for the
  start duration — the run's first chunk is where his speech began, so nothing he said before
  the decision is lost;
* he has FINISHED once it has stayed below the stop level for the end duration — his pause. The
  chunk before that pause is his last speech chunk;
* between the two levels a chunk neither starts speech nor counts as a pause (Silero's own
  hysteresis).

Every value is PROVISIONAL (`config.LISTEN_*`) until the calibration session derives them from
measured speech. A probability outside [0, 1] is refused, not clamped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from nyrel import config

CHUNK_SECONDS = config.VAD_CHUNK_SAMPLES / config.STT_RATE
"""Structural: one VAD probability per 512 samples at 16 kHz, 32 ms."""


@dataclass(frozen=True)
class BoundaryEvent:
    kind: str
    """"start" (he has started speaking) or "end" (he has finished)."""
    chunk: int
    """The chunk at which it was decided."""
    first_chunk: int
    """For "start": the first chunk of his speech. For "end": his last speech chunk."""


class SpeechBoundary:
    def __init__(self, start_level: float = config.LISTEN_START_LEVEL,
                 stop_level: float = config.LISTEN_STOP_LEVEL,
                 start_seconds: float = config.LISTEN_START_SECONDS,
                 end_seconds: float = config.LISTEN_END_SECONDS):
        if not 0.0 < stop_level <= start_level < 1.0:
            raise ValueError(f"levels must satisfy 0 < stop <= start < 1, got stop={stop_level}, start={start_level}")
        if not (start_seconds > 0.0 and end_seconds > 0.0):
            raise ValueError(f"durations must be positive, got start={start_seconds}, end={end_seconds}")
        self.start_level, self.stop_level = start_level, stop_level
        # Whole chunks: a decision can only be taken at a chunk, so a duration is the number of
        # chunks it takes to cover it, the next whole chunk up.
        self.start_chunks = max(1, math.ceil(start_seconds / CHUNK_SECONDS - 1e-9))
        self.end_chunks = max(1, math.ceil(end_seconds / CHUNK_SECONDS - 1e-9))
        self.speaking = False
        self._chunk = -1
        self._run = 0
        self._run_start = 0
        self._last_speech = -1

    def feed(self, probabilities: Iterable[float]) -> list[BoundaryEvent]:
        events = []
        for p in probabilities:
            p = float(p)
            if not (math.isfinite(p) and 0.0 <= p <= 1.0):
                raise ValueError(f"speech probability {p} outside [0, 1]; refused, not clamped")
            self._chunk += 1
            if not self.speaking:
                if p >= self.start_level:
                    if self._run == 0:
                        self._run_start = self._chunk
                    self._run += 1
                    if self._run >= self.start_chunks:
                        self.speaking, self._run = True, 0
                        self._last_speech = self._chunk
                        events.append(BoundaryEvent("start", self._chunk, self._run_start))
                else:
                    self._run = 0
            else:
                if p < self.stop_level:
                    self._run += 1
                    if self._run >= self.end_chunks:
                        self.speaking, self._run = False, 0
                        events.append(BoundaryEvent("end", self._chunk, self._last_speech))
                else:
                    self._run = 0
                    self._last_speech = self._chunk
        return events
