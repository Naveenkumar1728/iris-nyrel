"""A timestamped ring buffer of exact device samples: the AEC reference, carried from day one.

**Two clocks, and the difference between them is the measurement.** Samples are contiguous by
construction: sample `i` is `i / rate` after the first one. The device also reports a time for
each block (PortAudio's DAC or ADC time), and that clock is NOT the same one. Measured on this
machine (artifacts/audio_v9/dac_time_jitter.py, 8 s of silence to the output device):

  * the reported time settles over roughly the first 0.8 s to a constant BIAS of 6-8 ms --
    the device's own latency, not a gap;
  * after settling it JITTERS by about +/-1.5 ms (p95 9.7 ms against a median 5.9 ms bias);
  * there is a slow DRIFT between the two clocks, ~0.01 ms per 80 ms block.

So `timing()` fits a line to the reported times -- its intercept is the bias, its slope the
drift in parts per million -- and flags only the blocks whose reported time departs from that
line by more than `TIME_TOLERANCE_SECONDS`. A departure of about one block means the device
consumed more or fewer samples than it was handed, which is what would misalign an echo
canceller; steady bias and drift are what a canceller measures and compensates, and flagging
them says nothing.

**The first version flagged everything.** It compared each reported time against the sample
clock with a tolerance of ONE SAMPLE (20.8 us), chosen without measuring anything, and the
first real session reported 948 discontinuities in 949 blocks -- a detector that fires on
every block reports nothing at all.

**Reads refuse rather than pad.** Asking for samples that have been overwritten, or not yet
written, raises `LookupError`: zero-filling would hand a canceller a reference of silence
where the machine was in fact speaking.
"""

from __future__ import annotations

import threading

import numpy as np

from audio_io.constants import DEVICE_CHANNELS, DEVICE_RATE, TIME_TOLERANCE_SECONDS, TIME_WARM_UP_SECONDS


class RingBuffer:
    def __init__(self, seconds: float, rate: int = DEVICE_RATE, channels: int = DEVICE_CHANNELS):
        if seconds <= 0:
            raise ValueError(f"ring buffer length must be positive, got {seconds}")
        self.rate, self.channels = rate, channels
        self.capacity = int(round(seconds * rate))
        self._data = np.zeros((self.capacity, channels), dtype=np.float32)
        self._written = 0
        self._origin: float | None = None
        self.stamps: list[tuple[int, float]] = []
        self._lock = threading.Lock()

    @property
    def written(self) -> int:
        return self._written

    @property
    def origin(self) -> float | None:
        return self._origin

    def write(self, block: np.ndarray, device_time: float) -> None:
        block = np.asarray(block)
        if block.ndim != 2 or block.shape[1] != self.channels or block.dtype != np.float32:
            raise ValueError(f"expected float32 blocks of shape (n, {self.channels}), got {block.dtype} {block.shape}")
        n = block.shape[0]
        with self._lock:
            if self._origin is None:
                self._origin = float(device_time)
            self.stamps.append((self._written, float(device_time)))
            start = self._written % self.capacity
            first = min(n, self.capacity - start)
            self._data[start:start + first] = block[:first]
            if first < n:
                rest = n - first
                if rest > self.capacity:
                    raise ValueError(f"a {n}-sample block exceeds the buffer's {self.capacity} samples")
                self._data[:rest] = block[first:]
            self._written += n

    # ── the two clocks ──────────────────────────────────────────────────────
    def timing(self, tolerance: float = TIME_TOLERANCE_SECONDS,
               warm_up: float = TIME_WARM_UP_SECONDS) -> dict:
        """Bias, drift and departures of the device clock from the sample clock.

        Blocks inside `warm_up` are excluded from the fit -- the reported time settles over
        roughly the first second -- but are still checked against the fitted line, so a real
        gap early in a stream is not missed. With too few blocks to fit after the warm-up,
        every block is used.
        """
        with self._lock:
            stamps = list(self.stamps)
        if len(stamps) < 2:
            return {"blocks": len(stamps), "bias_s": None, "drift_ppm": None,
                    "residual_max_s": None, "departures": []}
        index = np.array([i for i, _ in stamps], dtype=float)
        times = np.array([t for _, t in stamps], dtype=float)
        settled = index >= warm_up * self.rate
        if settled.sum() < 2:
            settled = np.ones(len(index), dtype=bool)
        slope, intercept = np.polyfit(index[settled] / self.rate, times[settled], 1)
        residual = times - (intercept + slope * index / self.rate)
        departures = [(int(i), float(r)) for i, r in zip(index, residual) if abs(r) > tolerance]
        return {"blocks": len(stamps),
                "bias_s": float(intercept - (self._origin or 0.0)),
                "drift_ppm": float((slope - 1.0) * 1e6),
                "residual_max_s": float(np.max(np.abs(residual))),
                "departures": departures}

    @property
    def discontinuities(self) -> list[tuple[int, float]]:
        """Blocks whose reported time departs from the fitted device clock. See `timing`."""
        return self.timing()["departures"]

    # ── reads ───────────────────────────────────────────────────────────────
    def read(self, start_time: float, seconds: float) -> np.ndarray:
        with self._lock:
            if self._origin is None:
                raise LookupError("nothing has been written")
            first = int(round((start_time - self._origin) * self.rate))
            count = int(round(seconds * self.rate))
            oldest = max(0, self._written - self.capacity)
            if first < oldest or first + count > self._written or count < 0:
                raise LookupError(
                    f"samples {first}..{first + count} are not held (holding {oldest}..{self._written}); "
                    f"refusing to pad a reference with silence it did not contain")
            idx = (np.arange(first, first + count) % self.capacity)
            return self._data[idx].copy()
