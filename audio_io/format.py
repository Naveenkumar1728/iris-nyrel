"""Device format assertions, at open and whenever the device might have changed.

A Bluetooth headset switching from A2DP to its Hands-Free profile -- which Windows does
when anything opens the headset's microphone -- drops to 16 or 8 kHz mono under an open
stream, silently. So the format is asserted when a stream opens, and `DeviceWatch` re-reads
the device by NAME on every poll: an index can be reassigned, a name is what the user chose.
"""

from __future__ import annotations

from typing import Callable

from audio_io.constants import DEVICE_CHANNELS, DEVICE_RATE

HOST_API = "Windows WASAPI"


class FormatError(RuntimeError):
    """A device is not, or is no longer, 48 kHz 2-channel."""


def _query():
    import sounddevice as sd
    return sd.query_devices(), sd.query_hostapis()


def find_device(name: str | None, kind: str, query: Callable = _query) -> tuple[int, dict]:
    """The WASAPI device whose name contains `name`, or the WASAPI default for `kind`."""
    if kind not in ("input", "output"):
        raise ValueError(f"kind must be 'input' or 'output', got {kind!r}")
    devices, hostapis = query()
    apis = [i for i, api in enumerate(hostapis) if api["name"] == HOST_API]
    if not apis:
        raise FormatError(f"no {HOST_API} host API is available")
    api = apis[0]
    channels_key = f"max_{kind}_channels"
    if name is None:
        index = hostapis[api][f"default_{kind}_device"]
        if index < 0:
            raise FormatError(f"{HOST_API} reports no default {kind} device")
        return index, devices[index]
    matches = [(i, d) for i, d in enumerate(devices)
               if d["hostapi"] == api and name.lower() in d["name"].lower() and d[channels_key] > 0]
    if len(matches) != 1:
        raise FormatError(f"{len(matches)} {HOST_API} {kind} devices match {name!r}; need exactly one")
    return matches[0]


def assert_format(info: dict, kind: str, rate: float | None) -> float:
    """Refuse a device that is not stereo, or whose rate is not the one required of it.

    Returns the rate the device reports. `rate` is the rate it must report: DEVICE_RATE for
    input, which is structural (see constants), and for output the rate read at open. None
    accepts whatever the endpoint offers and hands it back, and the caller passes that value
    in on every later check -- so a silent renegotiation under an open stream is still
    caught, even though any rate was acceptable to begin with.

    The two causes of a refusal are distinguishable and the fix differs, so the message does
    not guess. Mono, at 8 or 16 kHz, is the Hands-Free profile, which Windows engages on its
    own. Stereo at another rate is the device's own default format, which only the user
    changes -- measured 2026-09-21, when the Buds offered 44100 Hz stereo on the correct A2DP
    profile and a message naming Hands-Free sent the search in the wrong direction.
    """
    actual = float(info["default_samplerate"])
    channels = int(info[f"max_{kind}_channels"])
    if channels != DEVICE_CHANNELS or (rate is not None and actual != rate):
        cause = ("A Bluetooth headset in its Hands-Free profile does this silently."
                 if channels < DEVICE_CHANNELS else
                 "This is the device's own default format rather than a profile switch; change it in "
                 "Sound Control Panel > Playback > Properties > Advanced.")
        wanted = f"{rate:g} Hz" if rate is not None else "any rate"
        raise FormatError(
            f"{info['name']!r} reports {actual:g} Hz, {channels} {kind} channel(s); expected "
            f"{wanted}, {DEVICE_CHANNELS} channel(s). {cause}")
    return actual


class DeviceWatch:
    """Re-reads one device by name and refuses if it vanished or changed format.

    `rate` is the rate the device must keep reporting: DEVICE_RATE for input, and for output
    the rate it reported at open. It is required, so there is no way to build a watch that
    silently checks nothing.
    """

    def __init__(self, name: str, kind: str, rate: float, query: Callable = _query):
        self.name, self.kind, self.rate, self._query = name, kind, rate, query

    def check(self) -> None:
        _, info = find_device(self.name, self.kind, self._query)
        assert_format(info, self.kind, self.rate)
