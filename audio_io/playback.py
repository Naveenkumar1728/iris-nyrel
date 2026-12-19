"""Playback at the device's own format, recording every sample handed to the device.

`to_device` converts the voice layer's samples (Kokoro: 24 kHz mono) to the device format:
stereo, at whatever rate the output endpoint reported when the stream opened, which is not
assumed to be the capture rate (see `constants.DEVICE_RATE`). The callback hands the device
whatever is queued -- zeros when nothing is --
and writes EXACTLY what it handed over into `reference`, a timestamped ring buffer keyed by
PortAudio's DAC time. That buffer is the echo canceller's reference for the speaker path.
Nothing consumes it in headphone mode; it exists now because an exact reference cannot be
reconstructed afterwards.

**Model output is validated, not coerced.** Samples outside [-1, 1] or non-finite are
refused before resampling, and a resampled signal that overshoots [-1, 1] is refused as
well: clipping at the device would be a clamp applied where nobody could see it.
"""

from __future__ import annotations

import collections
import threading
import time
from math import gcd

import numpy as np

from audio_io.constants import DEVICE_CHANNELS, block_samples
from audio_io.format import DeviceWatch, FormatError, assert_format, find_device
from audio_io.ring import RingBuffer


class PlaybackRefused(ValueError):
    """Samples that would be clipped or corrupted at the device."""


def to_device(samples: np.ndarray, rate: int, device_rate: int) -> np.ndarray:
    """Mono samples at `rate` -> float32 (n, 2) at `device_rate`, validated both sides."""
    from scipy.signal import resample_poly

    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1:
        raise PlaybackRefused(f"expected mono samples, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise PlaybackRefused("non-finite samples")
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 1.0:
        raise PlaybackRefused(f"peak {peak:.4f} exceeds full scale; refusing rather than clipping at the device")
    g = gcd(int(device_rate), int(rate))
    y = resample_poly(x, int(device_rate) // g, int(rate) // g) if rate != device_rate else x
    over = float(np.max(np.abs(y))) if len(y) else 0.0
    if over > 1.0:
        raise PlaybackRefused(f"resampling overshoots to {over:.4f}; refusing rather than clipping")
    return np.repeat(y.astype(np.float32)[:, None], DEVICE_CHANNELS, axis=1)


class Playback:
    def __init__(self, device: str | None = None, reference_seconds: float = 30.0, watch_seconds: float = 0.5):
        self.device = device
        self.reference: RingBuffer | None = None
        self.faults: list[str] = []
        self.error: BaseException | None = None
        self.watch_seconds = watch_seconds
        self._reference_seconds = reference_seconds
        self._rate: int | None = None
        self._pending: collections.deque = collections.deque()
        self._lock = threading.Lock()
        self._stream = None
        self._watching = threading.Event()

    def _open(self, rate: float) -> int:
        """Fix the output rate and build the reference at it, returning the rate.

        `start` calls this once the device has reported its rate; the tests call it directly,
        having no device. It is the only place the rate is set, so there is no second path
        for it to drift from.
        """
        if float(rate) != int(rate):
            raise PlaybackRefused(f"the device reports a non-integer rate {rate!r}")
        self._rate = int(rate)
        self.reference = RingBuffer(self._reference_seconds, rate=self._rate)
        return self._rate

    @property
    def rate(self) -> int | None:
        """The output device's own rate, known once a stream has opened."""
        return self._rate

    def play(self, samples: np.ndarray, rate: int) -> float:
        """Queue audio; returns its length in seconds at the device."""
        self.raise_if_faulted()
        if self._rate is None:
            raise PlaybackRefused("playback has not started, so the device's rate is unknown; "
                                  "refusing to resample to an assumed one")
        frames = to_device(samples, rate, self._rate)
        with self._lock:
            self._pending.append(frames)
        return len(frames) / self._rate

    @property
    def idle(self) -> bool:
        with self._lock:
            return not self._pending

    def flush(self) -> float:
        """Drop everything queued and not yet handed to the device; returns how many seconds of
        it there were. Barge-in (LISTEN-C): his speech stops her voice. What the device already
        holds — at most one block, 80 ms — still plays out; the reference records only what was
        actually handed to the device, so it stays exact."""
        with self._lock:
            dropped = sum(len(frames) for frames in self._pending)
            self._pending.clear()
        return dropped / self._rate if self._rate else 0.0

    def _callback(self, outdata, frames, time_info, status) -> None:
        if status:
            if status.output_underflow:
                self.faults.append("output_underflow")
            if status.output_overflow:
                self.faults.append("output_overflow")
        out = np.zeros((frames, DEVICE_CHANNELS), dtype=np.float32)
        filled = 0
        with self._lock:
            while filled < frames and self._pending:
                head = self._pending[0]
                take = min(frames - filled, len(head))
                out[filled:filled + take] = head[:take]
                filled += take
                if take == len(head):
                    self._pending.popleft()
                else:
                    self._pending[0] = head[take:]
        outdata[:] = out
        self.reference.write(out, getattr(time_info, "outputBufferDacTime", 0.0))

    def raise_if_faulted(self) -> None:
        if self.error is not None:
            raise self.error
        if self.faults:
            raise RuntimeError(f"playback reported {sorted(set(self.faults))} x{len(self.faults)}: audio was lost")

    def start(self) -> None:
        import sounddevice as sd

        index, info = find_device(self.device, "output")
        rate = self._open(assert_format(info, "output", None))    # any rate at open, pinned after
        self._name = info["name"]
        self._stream = sd.OutputStream(device=index, samplerate=rate, channels=DEVICE_CHANNELS,
                                       dtype="float32", blocksize=block_samples(rate),
                                       callback=self._callback)
        if self._stream.samplerate != rate or self._stream.channels != DEVICE_CHANNELS:
            raise FormatError(f"asked for {rate} Hz x{DEVICE_CHANNELS}, got "
                              f"{self._stream.samplerate} Hz x{self._stream.channels}")
        self._stream.start()
        self._watching.set()
        threading.Thread(target=self._watch, args=(DeviceWatch(self._name, "output", rate),),
                         daemon=True).start()

    def _watch(self, watch: DeviceWatch) -> None:
        while self._watching.is_set():
            try:
                watch.check()
            except BaseException as changed:
                self.error = changed
                return
            time.sleep(self.watch_seconds)

    def stop(self) -> dict:
        self._watching.clear()
        self._stream.stop()
        self._stream.close()
        self.raise_if_faulted()
        return {"device": self._name, "rate": self._rate, "reference_samples": self.reference.written,
                "reference_discontinuities": len(self.reference.discontinuities)}
