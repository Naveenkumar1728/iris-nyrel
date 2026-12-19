"""The audio I/O skeleton's assertions, without hardware.

Every failure these guard against arrives WITHOUT an error in real use, so each test builds
the failure explicitly -- a device in its hands-free format, a dropped block, a revoked
microphone -- and checks it is refused.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from audio_io import constants
from audio_io.capture import Capture, StreamFault
from audio_io.detectors import (ClockError, ConsentRevoked, DigitalSilence, RateError, assert_rate,
                                check_sample_clock, implied_rate)
from audio_io.format import DeviceWatch, FormatError, assert_format, find_device
from audio_io.playback import Playback, PlaybackRefused, to_device
from audio_io.ring import RingBuffer

RATE = constants.DEVICE_RATE


def tone(hz, seconds, rate, amplitude=0.3):
    t = np.arange(int(seconds * rate)) / rate
    return (amplitude * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def test_blocks_are_at_least_the_measured_80_ms():
    assert constants.BLOCK_SECONDS >= 0.080
    assert constants.BLOCK_SAMPLES == 3840


# ── format ─────────────────────────────────────────────────────────────────

def devices(mic_rate=48000.0, mic_channels=2, out_rate=48000.0, out_channels=2):
    listing = [
        {"name": "Speakers (Built-in Audio)", "hostapi": 1, "max_input_channels": 0,
         "max_output_channels": 2, "default_samplerate": 48000.0},
        {"name": "Headset (Example Buds)", "hostapi": 1, "max_input_channels": mic_channels,
         "max_output_channels": 0, "default_samplerate": mic_rate},
        {"name": "Headphones (Example Buds)", "hostapi": 1, "max_input_channels": 0,
         "max_output_channels": out_channels, "default_samplerate": out_rate},
    ]
    apis = [{"name": "MME", "default_input_device": -1, "default_output_device": -1},
            {"name": "Windows WASAPI", "default_input_device": 1, "default_output_device": 0}]
    return lambda: (listing, apis)


def test_a_device_at_48_khz_stereo_is_accepted():
    index, info = find_device("buds", "input", devices())
    assert index == 1
    assert assert_format(info, "input", constants.DEVICE_RATE) == 48000.0


def test_a_hands_free_profile_is_refused():
    _, info = find_device("buds", "input", devices(mic_rate=16000.0, mic_channels=1))
    with pytest.raises(FormatError, match="16000 Hz") as refused:
        assert_format(info, "input", constants.DEVICE_RATE)
    assert "Hands-Free" in str(refused.value)


def test_a_stereo_rate_mismatch_is_not_blamed_on_the_hands_free_profile():
    """44.1 kHz stereo is the device's own default format, not a profile switch.

    Measured live 2026-09-21: the Buds reported 'Headphones (Example Buds)' -- A2DP, the
    correct profile -- at 44100 Hz stereo, and the refusal named the one cause it could not be.
    """
    _, info = find_device("buds", "input", devices(mic_rate=44100.0))
    with pytest.raises(FormatError, match="default format") as refused:
        assert_format(info, "input", constants.DEVICE_RATE)
    assert "Hands-Free" not in str(refused.value)


def test_an_output_device_is_accepted_at_whatever_rate_it_reports():
    """Measured 2026-09-21: the Buds offered only 44100 Hz, on the correct A2DP profile.

    Output has no structural rate, so the endpoint's own rate is accepted and returned --
    the voice resamples to it. Requiring 48000 here made the voice refuse to speak on a
    day when Bluetooth had negotiated differently.
    """
    _, info = find_device("buds", "output", devices(out_rate=44100.0))
    assert assert_format(info, "output", None) == 44100.0


def test_an_output_device_in_hands_free_is_refused_although_any_rate_is_accepted():
    """What identifies Hands-Free is mono, not the rate -- so dropping the rate requirement
    on output costs nothing: the channel count still catches the profile switch."""
    _, info = find_device("buds", "output", devices(out_rate=16000.0, out_channels=1))
    with pytest.raises(FormatError, match="Hands-Free"):
        assert_format(info, "output", None)


def test_the_output_watch_catches_a_renegotiation_away_from_the_rate_seen_at_open():
    """Any rate is accepted at open; none may change under an open stream."""
    state = {"rate": 44100.0}
    watch = DeviceWatch("buds", "output", 44100.0, lambda: devices(out_rate=state["rate"])())
    watch.check()
    state["rate"] = 48000.0
    with pytest.raises(FormatError, match="48000 Hz"):
        watch.check()


def test_the_watch_catches_a_format_change_under_an_open_stream():
    state = {"rate": 48000.0, "channels": 2}
    watch = DeviceWatch("buds", "input", constants.DEVICE_RATE,
                        lambda: devices(state["rate"], state["channels"])())
    watch.check()
    state.update(rate=8000.0, channels=1)
    with pytest.raises(FormatError):
        watch.check()


def test_a_device_that_vanishes_is_refused():
    listing, apis = devices()()
    watch = DeviceWatch("buds", "input", constants.DEVICE_RATE, lambda: ([listing[0]], apis))
    with pytest.raises(FormatError, match="0 Windows WASAPI input devices"):
        watch.check()


# ── detectors ──────────────────────────────────────────────────────────────

def test_a_1_khz_tone_is_captured_at_the_assumed_rate():
    captured = tone(constants.TONE_HZ, 1.0, RATE)
    assert assert_rate(captured, RATE, constants.TONE_HZ) == pytest.approx(RATE, rel=1e-3)


def test_a_device_secretly_delivering_16_khz_is_detected():
    # Samples produced at 16 kHz but read as though they were 48 kHz.
    produced = tone(constants.TONE_HZ, 3.0, 16000)
    assert implied_rate(produced, RATE, constants.TONE_HZ) == pytest.approx(16000, rel=0.01)
    with pytest.raises(RateError):
        assert_rate(produced, RATE, constants.TONE_HZ)


def test_a_second_of_exact_zero_is_refused_as_revoked_consent():
    detector = DigitalSilence(RATE)
    block = np.zeros((constants.BLOCK_SAMPLES, 2), dtype=np.float32)
    with pytest.raises(ConsentRevoked):
        for _ in range(int(np.ceil(RATE / constants.BLOCK_SAMPLES))):
            detector.update(block)


def test_a_silent_room_is_not_revoked_consent():
    detector = DigitalSilence(RATE)
    rng = np.random.default_rng(5)
    for _ in range(40):                                        # 3.2 s of a very quiet, real room
        detector.update((rng.normal(0, 1e-5, (constants.BLOCK_SAMPLES, 2))).astype(np.float32))
    assert detector.run < RATE


def test_one_nonzero_sample_resets_the_silence_run():
    detector = DigitalSilence(RATE)
    block = np.zeros((constants.BLOCK_SAMPLES, 2), dtype=np.float32)
    for _ in range(12):
        detector.update(block)
    block[-5, 1] = 1e-7
    detector.update(block)
    assert detector.run == 4


def test_samples_matching_wall_clock_pass_and_a_dropped_block_is_refused():
    blocks = 125                                                 # 10 s
    check_sample_clock(blocks * constants.BLOCK_SAMPLES, 10.0, RATE, constants.BLOCK_SAMPLES, 0.01)
    with pytest.raises(ClockError):
        check_sample_clock((blocks - 3) * constants.BLOCK_SAMPLES, 10.0, RATE, constants.BLOCK_SAMPLES, 0.01)


# ── capture callback ───────────────────────────────────────────────────────

class Flags(SimpleNamespace):
    """A stand-in for PortAudio's CallbackFlags: truthy exactly when a flag is set."""

    def __bool__(self):
        return any(vars(self).values())


def test_an_overflow_flag_is_recorded_and_raised_in_the_callers_thread():
    capture = Capture()
    block = np.full((constants.BLOCK_SAMPLES, 2), 0.01, dtype=np.float32)
    capture._callback(block, len(block), SimpleNamespace(inputBufferAdcTime=1.0),
                      Flags(input_overflow=False, input_underflow=False))
    capture.raise_if_faulted()
    capture._callback(block, len(block), SimpleNamespace(inputBufferAdcTime=1.08),
                      Flags(input_overflow=True, input_underflow=False))
    with pytest.raises(StreamFault, match="input_overflow"):
        capture.raise_if_faulted()


def test_revoked_consent_detected_in_the_callback_is_raised_on_read():
    capture = Capture()
    zeros = np.zeros((constants.BLOCK_SAMPLES, 2), dtype=np.float32)
    for i in range(13):
        capture._callback(zeros, len(zeros), SimpleNamespace(inputBufferAdcTime=i * 0.08),
                          Flags(input_overflow=False, input_underflow=False))
    with pytest.raises(ConsentRevoked):
        capture.read(timeout=0.1)


# ── playback ───────────────────────────────────────────────────────────────

def test_voice_samples_convert_to_the_device_format_exactly():
    voice = tone(220.0, 0.5, 24000, amplitude=0.5)
    out = to_device(voice, 24000, RATE)
    assert out.shape == (len(voice) * 2, 2) and out.dtype == np.float32
    assert np.array_equal(out[:, 0], out[:, 1])


@pytest.mark.parametrize("bad", [np.array([0.2, 1.2, -0.1]), np.array([0.1, np.nan, 0.0])])
def test_samples_that_would_clip_or_corrupt_are_refused_not_clamped(bad):
    with pytest.raises(PlaybackRefused):
        to_device(bad, 24000, RATE)


def test_the_reference_holds_exactly_what_the_device_was_handed():
    playback = Playback(reference_seconds=2.0)
    playback._open(RATE)
    voice = tone(220.0, 0.2, 24000, amplitude=0.5)
    playback.play(voice, 24000)
    expected = to_device(voice, 24000, RATE)
    handed = []
    for i in range(4):
        outdata = np.empty((constants.BLOCK_SAMPLES, 2), dtype=np.float32)
        playback._callback(outdata, constants.BLOCK_SAMPLES, SimpleNamespace(outputBufferDacTime=5.0 + i * 0.08),
                           Flags(output_underflow=False, output_overflow=False))
        handed.append(outdata.copy())
    handed = np.concatenate(handed)
    assert np.array_equal(handed[:len(expected)], expected)
    assert np.all(handed[len(expected):] == 0.0)
    assert np.array_equal(playback.reference.read(5.0, len(handed) / RATE), handed)
    assert playback.reference.discontinuities == []


def test_the_voice_resamples_to_whatever_rate_the_device_reports():
    voice = tone(220.0, 0.5, 24000, amplitude=0.5)
    out = to_device(voice, 24000, 44100)
    assert out.shape == (22050, 2) and out.dtype == np.float32
    assert np.array_equal(out[:, 0], out[:, 1])


def test_playback_reports_length_at_the_device_rate_not_at_48_khz():
    playback = Playback(reference_seconds=2.0)
    playback._open(44100)
    seconds = playback.play(tone(220.0, 0.5, 24000, amplitude=0.5), 24000)
    assert seconds == pytest.approx(0.5, abs=1e-6)
    assert playback.reference.rate == 44100


def test_playback_refuses_to_queue_before_the_device_rate_is_known():
    """The rate is a fact about the device, so there is nothing to resample to until a
    stream has opened. Refuse rather than assume 48 kHz."""
    playback = Playback()
    with pytest.raises(PlaybackRefused, match="not started"):
        playback.play(tone(220.0, 0.1, 24000, amplitude=0.5), 24000)


# ── ring buffer ────────────────────────────────────────────────────────────

def test_the_ring_returns_exact_samples_by_time_across_wraparound():
    ring = RingBuffer(0.5)
    rng = np.random.default_rng(9)
    blocks = [rng.normal(0, 0.1, (3840, 2)).astype(np.float32) for _ in range(9)]  # 0.72 s into 0.5 s
    for i, b in enumerate(blocks):
        ring.write(b, 100.0 + i * 0.08)
    held = np.concatenate(blocks)[-ring.capacity:]
    assert np.array_equal(ring.read(100.0 + (ring.written - ring.capacity) / RATE, ring.capacity / RATE), held)


def test_the_ring_refuses_to_pad_what_it_no_longer_holds():
    ring = RingBuffer(0.5)
    for i in range(9):
        ring.write(np.full((3840, 2), 0.1, dtype=np.float32), 100.0 + i * 0.08)
    with pytest.raises(LookupError):
        ring.read(100.0, 0.1)


def stream_into(ring, times):
    block = np.full((constants.BLOCK_SAMPLES, 2), 0.1, dtype=np.float32)
    for t in times:
        ring.write(block, t)


def block_times(count, bias=0.0, jitter=0.0, drift_ppm=0.0, seed=4):
    """Device block times as a real device reports them: a latency bias, jitter, slow drift."""
    rng = np.random.default_rng(seed)
    step = constants.BLOCK_SECONDS * (1 + drift_ppm / 1e6)
    return [100.0 + bias + i * step + (rng.normal(0, jitter) if jitter else 0.0) for i in range(count)]


def test_device_latency_and_jitter_are_not_called_gaps():
    """Measured on this machine: a 6-8 ms bias after settling, jitter ~±1.5 ms, slow drift.

    The first version compared against the sample clock with a one-sample tolerance and
    flagged 948 of 949 blocks in a real session.
    """
    ring = RingBuffer(30.0)
    stream_into(ring, block_times(100, bias=0.007, jitter=0.0015, drift_ppm=130))
    timing = ring.timing()
    assert timing["departures"] == []
    # The drift estimate is a least-squares slope through jittering points, so its precision
    # is bounded by the jitter: ±1.5 ms over an 8 s window pins it to roughly ±25 ppm at one
    # sigma. ±75 ppm is three of those. A tighter bound here tests the estimator's noise, not
    # the code -- the first version asserted ±20 and failed on a 153 ppm estimate of a 130 ppm
    # drift.
    assert timing["drift_ppm"] == pytest.approx(130, abs=75)
    assert timing["residual_max_s"] < constants.TIME_TOLERANCE_SECONDS


def test_a_dropped_block_is_still_a_gap():
    ring = RingBuffer(30.0)
    times = block_times(60, bias=0.007, jitter=0.0005)
    times = times[:40] + [t + constants.BLOCK_SECONDS for t in times[40:]]   # one block's worth vanishes
    stream_into(ring, times)
    departures = ring.discontinuities
    assert departures, "a whole block of missing time must be reported"
    assert any(abs(r) > constants.BLOCK_SECONDS / 2 for _, r in departures)


def test_a_gap_during_the_warm_up_is_not_missed():
    """Early blocks are left out of the FIT, but still checked against it."""
    ring = RingBuffer(30.0)
    times = block_times(60, bias=0.007, jitter=0.0005)
    times = times[:3] + [t + constants.BLOCK_SECONDS for t in times[3:]]
    stream_into(ring, times)
    assert any(i < constants.TIME_WARM_UP_SECONDS * RATE for i, _ in ring.discontinuities)
