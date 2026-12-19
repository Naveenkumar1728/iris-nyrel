"""The audio skeleton against the real devices. OPT-IN, and it makes sound.

Set NYREL_AUDIO_TESTS=1 to run. Never part of an ordinary run: it opens the microphone and, for
the tone test, plays through the SPEAKERS so the microphone can hear it -- headphone mode cannot
loop a tone back, which is exactly why headphone mode needs no echo cancellation.
"""

import os
import time

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("NYREL_AUDIO_TESTS") != "1",
                                reason="opens real audio devices; set NYREL_AUDIO_TESTS=1")

from audio_io import constants  # noqa: E402
from audio_io.capture import Capture  # noqa: E402
from audio_io.detectors import assert_rate  # noqa: E402
from audio_io.playback import Playback  # noqa: E402


def record(capture, seconds):
    blocks, got = [], 0
    while got < seconds * constants.DEVICE_RATE:
        _, block = capture.read(timeout=2.0)
        blocks.append(block)
        got += len(block)
    return np.concatenate(blocks)


def test_three_seconds_of_real_capture_pass_every_assertion():
    capture = Capture(device="Microphone Array")
    capture.start()
    audio = record(capture, 3.0)
    summary = capture.stop()                                   # raises on faults or a clock mismatch
    assert summary["samples"] >= 3 * constants.DEVICE_RATE
    assert float(np.sqrt(np.mean(audio ** 2))) > 0.0            # a real room, not digital silence


def test_a_1_khz_tone_through_the_speakers_is_captured_at_48_khz():
    capture, playback = Capture(device="Microphone Array"), Playback(device="Speakers")
    capture.start()
    playback.start()
    t = np.arange(24000 * 2) / 24000
    playback.play(0.2 * np.sin(2 * np.pi * constants.TONE_HZ * t), 24000)
    time.sleep(0.3)
    audio = record(capture, 1.5)
    playback.stop()
    capture.stop()
    assert_rate(audio.mean(axis=1), constants.DEVICE_RATE, constants.TONE_HZ)
