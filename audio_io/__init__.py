"""Audio device I/O: the microphone in, the voice out, and the exact record of what was played.

**Beside `nyrel/`, not inside it -- and why the voice layer's precedent does not apply.**
No attach point was recorded on disk (the phase-0 notes and the architecture doc were both
searched), so this is the decision, made here. `nyrel/` is the model-free core plus two
lazy-import exceptions, `llm/` and `voice/`, and both of those turn inputs into DATA: text
and a sample array. Nothing in them touches the operating system, runs on a real-time
thread, or fails by setting a flag instead of raising. Device I/O does all three. A
PortAudio callback cannot raise; a buffer underrun drops audio silently; a Bluetooth
headset switching to its hands-free profile changes the sample rate underneath an open
stream; a user revoking microphone consent produces digital silence rather than an error.
Those are a different kind of failure from anything in `nyrel/`, and keeping them in their
own package keeps the dependency one-directional: `nyrel` never imports a device library,
and `audio_io` never imports `nyrel`. The two meet in a runtime loop that does not exist
yet, which hands `nyrel.voice`'s samples to `Playback` and `Capture`'s blocks to STT.

**Every failure mode measured in phase 0 is an assertion here, raised in the caller's
thread.** Callbacks record; `raise_if_faulted()`, `read()` and `stop()` raise:
  * device format at open and on every watch poll: 48 kHz, 2 channels (`format`);
  * blocks of 80 ms: the measured maximum scheduling gap during prompt evaluation was
    74 ms, with 45% overflow at 20 ms blocks, 0.14% at 60 ms and none at 80 ms; threads
    are NOT capped, which cost 32-45% of prompt-evaluation speed (`constants`);
  * zero overflow and underflow flags, and samples received matching wall-clock time by
    the rate, because an underrun drops audio without raising (`capture`, `playback`);
  * a second of EXACT digital zero from the microphone means consent was revoked, and is
    refused rather than transcribed as silence (`detectors`);
  * a known tone must be captured at the assumed rate (`detectors.implied_rate`).

**The AEC reference is carried from the start.** `Playback` writes the exact samples it
hands the device into a timestamped ring buffer (`ring`). Nothing consumes it yet --
headphone mode needs no echo cancellation -- but reconstructing an exact reference later
is much harder than keeping one now.
"""
