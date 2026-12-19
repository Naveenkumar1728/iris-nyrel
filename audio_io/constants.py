"""Device-level constants, each with where it came from."""

DEVICE_RATE = 48000
"""The CAPTURE rate, and structural rather than preferred: `nyrel.stt.vad.Decimator`
reaches Silero's 16 kHz by an integer factor of 3, and 48000 / 3 = 16000 exactly. No other
rate a Windows endpoint offers divides to 16 kHz, so capturing at 44100 would put a
fractional resampler in front of the VAD. Input is refused at any other rate.

PLAYBACK DOES NOT USE THIS -- the output rate is read from the device when the stream
opens. Measured 2026-09-21: the same headphones reported 48000 Hz in phase 0 and
offered only 44100 Hz that evening, on the correct A2DP profile both times, with no
setting changed in between and 48000 absent from the endpoint's format list. A Bluetooth
endpoint's advertised rate is not stable across connections, so requiring a particular one
means the voice refuses to speak on some days and not others. On output what is asserted
is the channel count, plus that the rate does not change under an open stream.

CONSEQUENCE, recorded where it will be found: with capture at 48000 and playback at the
device's own rate, the AEC reference in `ring.RingBuffer` is no longer at the microphone's
rate, so an echo canceller has to resample between the two. Nothing consumes the reference
in headphone mode, so nothing is broken today."""

DEVICE_CHANNELS = 2
"""Stereo, both directions -- and what actually identifies the Hands-Free profile, which
drops to mono at 16 or 8 kHz. Asserted at open and on the name-based watch, both
directions, which is why dropping the rate requirement on output costs nothing."""

BLOCK_SECONDS = 0.080
"""Measured, not chosen (artifacts/audio_0b/t3_deadlines.json). During prompt evaluation at
8 threads the audio thread's wake-up gap reached 74.25 ms; blocks of 20 ms overflowed 45.44%
of the time, 40 ms 1.9%, 60 ms 0.14%. 80 ms is the first measured size above the maximum gap.
Capping llama.cpp's threads instead cost 32-45% of prompt-evaluation speed."""

def block_samples(rate: float) -> int:
    """BLOCK_SECONDS at `rate`. Playback runs at the output device's own rate, so its
    block size is not necessarily the capture block size."""
    return int(round(BLOCK_SECONDS * rate))


BLOCK_SAMPLES = block_samples(DEVICE_RATE)
"""The CAPTURE block size. Playback computes its own from the device's rate."""

DIGITAL_SILENCE_SECONDS = 1.0
"""Phase-0 detector: a real microphone never delivers exact zeros, even in a silent room
(measured floor -47 to -63 dBFS). One second of EXACT 0.0 means Windows' microphone consent
was revoked, or the device was muted at the driver. The test is structural -- exact zero
against any analogue signal at all -- so there is no level threshold to derive."""

TONE_HZ = 1000.0
"""The known frequency for the capture-rate detector."""

TIME_WARM_UP_SECONDS = 1.0
TIME_TOLERANCE_SECONDS = 0.010
"""How far the device's reported block time may depart from its own fitted clock before the
block is called a gap. Measured (artifacts/audio_v9/dac_time_jitter.py): the reported time
settles over roughly the first 0.8 s to a 6-8 ms bias -- the device's latency -- then jitters
about +/-1.5 ms around it, with a slow drift of ~0.01 ms per block. 10 ms sits well above that
jitter and well below one 80 ms block, which is the size of a real gap.

The first version compared against the SAMPLE clock with a tolerance of one sample (20.8 us),
derived from nothing, and flagged 948 of 949 blocks in the first real session."""
