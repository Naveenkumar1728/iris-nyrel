"""Cheap detectors for failures that arrive without an error. Pure numpy."""

from __future__ import annotations

import numpy as np

from audio_io.constants import DIGITAL_SILENCE_SECONDS


class ConsentRevoked(RuntimeError):
    """The microphone delivered exact digital silence: consent revoked or the device muted."""


class ClockError(RuntimeError):
    """Samples received do not match wall-clock time: audio was dropped or duplicated."""


class RateError(RuntimeError):
    """A known tone was captured at a rate other than the one assumed."""


def dominant_frequency(samples: np.ndarray, rate: int) -> float:
    """Peak frequency of a mono signal, refined by parabolic interpolation between FFT bins."""
    x = np.asarray(samples, dtype=np.float64)
    x = (x - x.mean()) * np.hanning(len(x))
    spectrum = np.abs(np.fft.rfft(x))
    k = int(np.argmax(spectrum[1:])) + 1
    if 0 < k < len(spectrum) - 1:
        a, b, c = np.log(spectrum[k - 1:k + 2] + 1e-20)
        k = k + 0.5 * (a - c) / (a - 2 * b + c)
    return float(k * rate / len(x))


def implied_rate(samples: np.ndarray, assumed_rate: int, true_hz: float) -> float:
    """The rate the device actually delivered at, from a tone of known frequency.

    A tone of `true_hz` read at `assumed_rate` appears at true_hz * assumed / actual, so a
    device secretly delivering 16 kHz while 48 kHz is assumed shows a 1 kHz tone at 3 kHz.
    """
    return assumed_rate * true_hz / dominant_frequency(samples, assumed_rate)


def assert_rate(samples: np.ndarray, assumed_rate: int, true_hz: float) -> float:
    """Refuse a capture whose tone implies a different rate by more than one FFT bin's worth."""
    actual = implied_rate(samples, assumed_rate, true_hz)
    resolution = assumed_rate / len(samples)                     # one FFT bin, in Hz
    tolerance = assumed_rate * resolution / true_hz              # that bin, as a rate error
    if abs(actual - assumed_rate) > tolerance:
        raise RateError(f"a {true_hz:g} Hz tone implies {actual:.0f} Hz sampling, not the assumed {assumed_rate}")
    return actual


class DigitalSilence:
    """Tracks consecutive samples of EXACT zero across blocks.

    Structural, not a level threshold: a real microphone in a silent room still delivers
    noise, so any non-zero sample resets the run. A run reaching DIGITAL_SILENCE_SECONDS is
    refused.
    """

    def __init__(self, rate: int, seconds: float = DIGITAL_SILENCE_SECONDS):
        self.limit = int(round(seconds * rate))
        self.run = 0

    def update(self, block: np.ndarray) -> None:
        flat = np.asarray(block).reshape(-1, np.asarray(block).shape[-1] if np.asarray(block).ndim > 1 else 1)
        zero_frames = np.all(flat == 0.0, axis=1)
        if zero_frames.all():
            self.run += len(zero_frames)
        else:
            last_nonzero = len(zero_frames) - 1 - int(np.argmax(zero_frames[::-1] == False))  # noqa: E712
            self.run = len(zero_frames) - 1 - last_nonzero
        if self.run >= self.limit:
            raise ConsentRevoked(
                f"{self.run} consecutive samples of exact digital zero: microphone consent was revoked "
                f"or the device is muted; refusing to treat that as a silent room")


def check_sample_clock(samples_received: int, elapsed_seconds: float, rate: int, block_samples: int,
                       latency_seconds: float) -> None:
    """Refuse when samples received and wall-clock time disagree by more than delivery allows.

    Callbacks deliver in whole blocks, and the stream's latency shifts when the first one
    arrives, so a correct stream can be up to one block plus its latency away from
    elapsed * rate -- that is the tolerance, and it is structural. Anything beyond it means
    samples were dropped or duplicated.
    """
    expected = elapsed_seconds * rate
    tolerance = block_samples + latency_seconds * rate
    if abs(samples_received - expected) > tolerance:
        raise ClockError(
            f"received {samples_received} samples in {elapsed_seconds:.3f} s; expected {expected:.0f} ± "
            f"{tolerance:.0f} at {rate} Hz -- audio was dropped or duplicated without an error")
