"""Microphone capture at the device's own format, with every silent failure made loud.

The PortAudio callback runs on a real-time thread and must not raise, so it only RECORDS:
status flags, the sample count, digital-silence runs, and blocks. Every check raises in the
caller's thread -- in `read`, in `raise_if_faulted`, and in `stop`, which also checks that
the samples received match wall-clock time by the rate.
"""

from __future__ import annotations

import queue
import threading
import time

import numpy as np

from audio_io.constants import BLOCK_SAMPLES, DEVICE_CHANNELS, DEVICE_RATE
from audio_io.detectors import ConsentRevoked, DigitalSilence, check_sample_clock
from audio_io.format import DeviceWatch, assert_format, find_device


class StreamFault(RuntimeError):
    """The audio stream reported overflow or underflow: samples were lost."""


class Capture:
    def __init__(self, device: str | None = None, watch_seconds: float = 0.5):
        self.device = device
        self.watch_seconds = watch_seconds
        self.blocks: queue.Queue = queue.Queue()
        self.samples = 0
        self.faults: list[str] = []
        self.error: BaseException | None = None
        self._silence = DigitalSilence(DEVICE_RATE)
        self._stream = None
        self._started_at: float | None = None
        self._watching = threading.Event()

    # ── the real-time side: record, never raise ───────────────────────────
    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            if status.input_overflow:
                self.faults.append("input_overflow")
            if status.input_underflow:
                self.faults.append("input_underflow")
        block = np.array(indata, dtype=np.float32, copy=True)
        self.samples += frames
        try:
            self._silence.update(block)
        except ConsentRevoked as revoked:
            self.error = revoked
        self.blocks.put((getattr(time_info, "inputBufferAdcTime", 0.0), block))

    # ── the caller's side: raise ──────────────────────────────────────────
    def raise_if_faulted(self) -> None:
        if self.error is not None:
            raise self.error
        if self.faults:
            raise StreamFault(f"capture reported {sorted(set(self.faults))} x{len(self.faults)}: audio was lost")

    def start(self) -> None:
        import sounddevice as sd

        index, info = find_device(self.device, "input")
        assert_format(info, "input", DEVICE_RATE)     # structural: the VAD decimator needs 48 kHz
        self._name = info["name"]
        self._stream = sd.InputStream(device=index, samplerate=DEVICE_RATE, channels=DEVICE_CHANNELS,
                                      dtype="float32", blocksize=BLOCK_SAMPLES, callback=self._callback)
        if self._stream.samplerate != DEVICE_RATE or self._stream.channels != DEVICE_CHANNELS:
            raise RuntimeError(f"stream opened at {self._stream.samplerate} Hz x{self._stream.channels}")
        self._stream.start()
        self._started_at = time.monotonic()
        self._watching.set()
        threading.Thread(target=self._watch, args=(DeviceWatch(self._name, "input", DEVICE_RATE),),
                         daemon=True).start()

    def _watch(self, watch: DeviceWatch) -> None:
        while self._watching.is_set():
            try:
                watch.check()
            except BaseException as changed:          # recorded; raised in the caller's thread
                self.error = changed
                return
            time.sleep(self.watch_seconds)

    def read(self, timeout: float = 1.0) -> tuple[float, np.ndarray]:
        self.raise_if_faulted()
        item = self.blocks.get(timeout=timeout)
        self.raise_if_faulted()
        return item

    def stop(self) -> dict:
        self._watching.clear()
        elapsed = time.monotonic() - self._started_at
        latency = float(self._stream.latency)
        self._stream.stop()
        self._stream.close()
        self.raise_if_faulted()
        check_sample_clock(self.samples, elapsed, DEVICE_RATE, BLOCK_SAMPLES, latency)
        return {"device": self._name, "samples": self.samples, "elapsed_s": elapsed, "latency_s": latency}
