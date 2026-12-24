"""Real listening (LISTEN-A..D, planning session 2026-10-21): microphone → Silero VAD → his start
and end of speaking → whisper.cpp → his turn → her voice, with barge-in. HEADPHONES ONLY.

This is the runtime loop `audio_io`'s own docstring says does not exist yet: where `Capture`'s
blocks reach hearing and `nyrel.voice`'s samples reach `Playback`. It lives in `app/`, beside
`app.build`, because it wires devices and models; `nyrel` still never imports a device library.

**What reaches her is unchanged** (LISTEN-D): `Transcript.spoken` — his words exactly as heard,
with the engine's annotations left out (D-ANN). The loop adds no text of its own, anywhere.
His loudness is the RMS of his utterance's own audio, as the live checks measured it.

**His start and end of speaking** come from `nyrel.stt.boundary.SpeechBoundary` on the
continuous VAD probability (LISTEN-B). Every value is PROVISIONAL until the calibration session
derives them from measured speech. His utterance runs from the
chunk where his speech began (not where the decision was taken) to the end of his last speech
chunk, so nothing he said is cut.

**Barge-in** (LISTEN-C): when his speech starts while she is answering — her reply still being
generated, or still being voiced — the loop calls `worker.abort()` (the existing abort path:
lock-free, read by llama.cpp between graph computations) and `playback.flush()`.

**What an interrupted turn stores** (the lead's decision of 2026-10-22): his words as heard, and
her reply up to where she was actually cut off. Every turn is two-phase here: `take_turn(...,
defer_reply=True)` writes his words when her reply exists; `finish_turn(said)` writes her reply as
far as she said it — all of it when she finished, the words whose sound had fully played when he
cut her off (`timing.spoken_prefix` on the voice's own word timing and the audio actually handed
to the device), nothing when she was stopped before speaking or her voice could not say it.
Aborted while generating, the orchestrator itself stores his words and nothing of hers.

**She starts once her first two sentences are ready, while the rest is prepared** (the lead,
2026-12-14). Same words, only the timing changes. Her whole reply still exists before she speaks;
each `poll` then prepares one more sentence and queues it behind the last. Two, because a short
first sentence alone was often over before the second was ready. So:
* she has FINISHED only when every sentence was queued and played. An empty queue with sentences
  still to come is a gap, not an end, and she still counts as speaking, so he can cut in there;
* a sentence that becomes ready after he cut in is thrown away;
* if a sentence fails, she stops after what is already queued, and what she said is stored.

**Headphones only.** There is no echo cancellation: through speakers the microphone would hear
her own voice and she would interrupt herself. So the loop refuses to start unless told it is on
headphones.

Two threads in production: the capture thread calls `feed` for every 80 ms block (VAD, the
boundary, barge-in — all fast); the turn thread calls `poll` (hearing, her turn, her voice — all
slow). Neither blocks the other. Tests call both by hand.

    python -m app.listen --headphones [--device "Microphone Array"]
"""

from __future__ import annotations

import collections
import logging
import queue
import threading
from dataclasses import dataclass, field

import numpy as np

from nyrel import config
from nyrel.llm.backend import GenerationAborted
from nyrel.stt.boundary import SpeechBoundary
from nyrel.stt.transcript import TranscriptError
from nyrel.voice import speakable, timing

LOG = logging.getLogger("nyrel.listen")
DEVICE_RATE = 48000
"""Structural: the capture rate (`audio_io.constants.DEVICE_RATE`); 48000 / 3 = 16 kHz exactly."""
PER_CHUNK = config.VAD_CHUNK_SAMPLES * (DEVICE_RATE // config.STT_RATE)
"""Device samples per VAD chunk: 512 at 16 kHz is 1536 at 48 kHz."""
SENTENCES_BEFORE_SPEAKING = 2
"""The lead's ruling, 2026-12-14. Measured on 12 stored replies (`artifacts/voice_names/
first_sentence.json`): starting with one left a silence inside 6 of them, with two inside none."""


@dataclass
class _Turn:
    future: object
    words: str
    stage: str = "generating"          # generating -> preparing -> speaking -> finishing
    interrupted: bool = False
    text: str = ""                     # her reply as generated
    marks: object = None               # when each of its words ends in her voice (render_marked)
    to_voice: collections.deque = field(default_factory=collections.deque)   # sentences not yet queued
    ready: list = field(default_factory=list)      # sentences prepared and not yet queued: (start, samples, marks)
    dominance: float = 0.0
    arousal: float = 0.0               # P1, R1 (no effect while their strengths are unset)
    pleasure: float = 0.0              # S1 (no effect while its strength is unset)
    failed: bool = False               # a sentence could not be voiced: she stops after the last queued
    voiced_seconds: float = 0.0        # how long the voice queued so far is
    dropped_seconds: float = 0.0       # how much of it was never handed to the device (barge-in)
    finish: object = None             # the finish_turn job


@dataclass
class _History:
    """Device audio by absolute sample index, trimmed to what an utterance can still need."""

    blocks: collections.deque = field(default_factory=collections.deque)
    start: int = 0                     # absolute index of the first sample held
    end: int = 0                       # absolute index one past the last sample held

    def append(self, block: np.ndarray) -> None:
        self.blocks.append(np.asarray(block, dtype=np.float32))
        self.end += len(block)

    def slice(self, a: int, b: int) -> np.ndarray:
        if a < self.start:
            raise RuntimeError(f"audio from sample {a} was trimmed (held from {self.start}); refusing to "
                               f"hand over a cut utterance")
        audio = np.concatenate(list(self.blocks)) if self.blocks else np.zeros((0, 2), np.float32)
        return audio[a - self.start:b - self.start]

    def trim_before(self, keep_from: int) -> None:
        while self.blocks and self.start + len(self.blocks[0]) <= keep_from:
            self.start += len(self.blocks.popleft())


class ListeningLoop:
    def __init__(self, worker, hearing, vad, decimator, voice, playback, *, headphones: bool,
                 boundary: SpeechBoundary | None = None, voice_rate: int = config.VOICE_SAMPLE_RATE):
        if not headphones:
            raise NotImplementedError(
                "listening with barge-in needs headphones: there is no echo cancellation, so through "
                "speakers the microphone would hear her own voice and she would interrupt herself")
        self.worker, self.hearing, self.vad, self.decimator = worker, hearing, vad, decimator
        self.voice, self.playback, self.voice_rate = voice, playback, voice_rate
        self.boundary = boundary or SpeechBoundary()
        self._history = _History()
        self._utterance_start: int | None = None
        self._utterances: queue.Queue = queue.Queue()
        self._turn: _Turn | None = None
        self._lock = threading.Lock()
        self.refusals = 0
        """Utterances whose transcript was refused (no speech): nothing was sent. Counted."""
        self.interrupted = 0
        """Her answers stopped by his speech (barge-in). Counted."""
        self.failures: list[BaseException] = []
        """Turns or renders that failed for any other reason. Kept, never swallowed."""

    # ── the capture thread ──────────────────────────────────────────────────
    def feed(self, block: np.ndarray) -> None:
        """One device block (frames x 2 at 48 kHz): VAD, the boundary, barge-in. Fast."""
        self._history.append(block)
        for event in self.boundary.feed(self.vad.process(self.decimator(block))):
            if event.kind == "start":
                self._utterance_start = event.first_chunk * PER_CHUNK
                LOG.info("his speech started (chunk %d, decided at %d)", event.first_chunk, event.chunk)
                if self.she_is_speaking():
                    self._barge_in()
            else:
                end = (event.first_chunk + 1) * PER_CHUNK
                audio = self._history.slice(self._utterance_start, end)
                LOG.info("his speech ended (%.2f s)", len(audio) / DEVICE_RATE)
                self._utterances.put(audio)
                self._utterance_start = None
        # Keep what an utterance can still need: all of it while he speaks, otherwise the chunks
        # a start decision can reach back over.
        if self._utterance_start is not None:
            self._history.trim_before(self._utterance_start)
        else:
            reach = (self.boundary.start_chunks + 2) * PER_CHUNK
            self._history.trim_before(self._history.end - reach - len(block))

    def she_is_speaking(self) -> bool:
        """Her answer is under way: still being generated, or still being voiced."""
        with self._lock:
            turn = self._turn
            if turn is None or turn.interrupted:
                return False
            return turn.stage in ("generating", "preparing") or (
                turn.stage == "speaking" and (bool(turn.to_voice) or not self.playback.idle))

    def _barge_in(self) -> None:
        # Flag, stop her voice and note how much of it was never played, all under one lock: the
        # turn thread starts her voice under the same lock, so the two cannot interleave, and
        # what she actually said is known exactly when the turn is finished.
        with self._lock:
            turn = self._turn
            if turn is not None:
                turn.interrupted = True
            dropped = self.playback.flush()
            if turn is not None and turn.stage == "speaking":
                turn.dropped_seconds = dropped
        self.worker.abort()
        self.interrupted += 1
        LOG.info("barge-in: her answer stopped")

    # ── the turn thread ─────────────────────────────────────────────────────
    def poll(self) -> None:
        """Advance her side without blocking: finish a turn, voice it, or start the next."""
        with self._lock:
            turn = self._turn
        if turn is not None:
            if turn.stage == "generating" and turn.future.done():
                self._finish(turn)
            elif turn.stage in ("preparing", "speaking"):
                if turn.interrupted:
                    self._close(turn, self._said(turn))
                elif turn.to_voice:
                    self._voice_next(turn)
                elif self.playback.idle:
                    # every sentence was played: she said all of it (or, after one failed, the rest)
                    self._close(turn, self._said(turn) if turn.failed else turn.text)
            elif turn.stage == "finishing" and turn.finish.done():
                error = turn.finish.exception()
                if error is not None:
                    self.failures.append(error)
                    LOG.error("her reply could not be stored: %s: %s", type(error).__name__, error)
                self._clear(turn)
        with self._lock:
            busy = self._turn is not None
        if not busy and not self._utterances.empty():
            self._start(self._utterances.get())

    def _start(self, audio: np.ndarray) -> None:
        try:
            heard = self.hearing.hear(audio, DEVICE_RATE)
        except TranscriptError as refusal:
            self.refusals += 1
            LOG.info("his utterance was refused, nothing sent: %s", refusal)
            return
        loudness = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
        # His words as heard (D-ANN). Deferred: her reply is stored by `finish_turn`, as far as she
        # actually said it (the lead's decision of 2026-10-22).
        future = self.worker.take_turn(heard.spoken, loudness, defer_reply=True)
        with self._lock:
            self._turn = _Turn(future, heard.spoken)

    def _finish(self, turn: _Turn) -> None:
        error = turn.future.exception()
        if error is not None:
            # Aborted while generating: the orchestrator stored his words and nothing of hers
            # (she had said nothing). Any other failure wrote nothing at all.
            if not isinstance(error, GenerationAborted):
                self.failures.append(error)
                LOG.error("her turn failed: %s: %s", type(error).__name__, error)
            self._clear(turn)
            return
        if turn.interrupted:                               # stopped after it was generated:
            self._close(turn, "")                          # she said nothing of it
            return
        result = turn.future.result()
        pad = result.applied.pad
        turn.text, turn.dominance = result.response, float(pad.dominance)
        turn.arousal, turn.pleasure = float(pad.arousal), float(pad.pleasure)
        try:
            turn.to_voice.extend(self._sentences(turn.text))
        except Exception as error:
            self._could_not_voice(turn, error)
            return
        self._voice_next(turn)

    def _sentences(self, text: str) -> list[tuple[int, int]]:
        """Where each sentence the voice will say sits in her reply as written. The voice itself
        decides (`spoken_pieces`); one without sentences is given the whole reply at once."""
        pieces = getattr(self.voice, "spoken_pieces", None)
        if pieces is None:
            return [(0, len(text))]
        clean, origin = speakable.without_emphasis(text)
        return [(origin[a], origin[b]) for a, b in pieces(clean)]

    def _voice_next(self, turn: _Turn) -> None:
        """Prepare her next sentence (slow). She starts when `SENTENCES_BEFORE_SPEAKING` are ready, or
        all there are; from then on each is queued behind what is already sounding."""
        start, end = turn.to_voice[0]
        try:
            samples, marks = self._render(turn.text[start:end], turn.dominance, turn.arousal, turn.pleasure)
        except Exception as error:                         # the voice refused (VoiceError) or failed
            self._could_not_voice(turn, error)
            return
        turn.to_voice.popleft()
        turn.ready.append((start, samples, marks))
        with self._lock:
            waiting = (not turn.voiced_seconds and bool(turn.to_voice)
                       and len(turn.ready) < SENTENCES_BEFORE_SPEAKING and not turn.interrupted)
            if waiting:
                turn.stage = "preparing"
        if not waiting:
            self._queue_ready(turn)

    def _queue_ready(self, turn: _Turn) -> None:
        """Hand what is prepared to the device, in order, unless he cut in meanwhile."""
        ready, turn.ready = turn.ready, []
        try:
            with self._lock:
                interrupted = turn.interrupted
                if not interrupted:
                    if turn.voiced_seconds and self.playback.idle:
                        LOG.info("a gap: her next sentence was not ready in time")
                    for start, samples, marks in ready:
                        before = turn.voiced_seconds
                        turn.voiced_seconds += self.playback.play(samples, self.voice_rate)
                        turn.stage = "speaking"
                        if marks is not None:
                            turn.marks = (turn.marks or []) + [(before + s, start + c) for s, c in marks]
        except Exception as error:                         # the device refused
            self._could_not_voice(turn, error)
            return
        if interrupted:
            self._close(turn, self._said(turn))            # what was prepared is thrown away

    def _could_not_voice(self, turn: _Turn, error: BaseException) -> None:
        """Nothing after a missing sentence is said. What came before it is played out and stored;
        with nothing before it, she said nothing."""
        self.failures.append(error)
        before = bool(turn.voiced_seconds or turn.ready)
        LOG.error("her reply could not be voiced%s: %s", " to its end" if before else "", error)
        with self._lock:
            turn.failed = True
            turn.to_voice.clear()
        if turn.ready:
            self._queue_ready(turn)
        elif not turn.voiced_seconds:
            self._close(turn, "")

    @staticmethod
    def _said(turn: _Turn) -> str:
        """Her reply as far as its sound was actually handed to the device."""
        played = max(0.0, turn.voiced_seconds - turn.dropped_seconds)
        return timing.spoken_prefix(turn.text, turn.marks, played) if turn.marks else ""

    def _render(self, text: str, dominance: float, arousal: float = 0.0, pleasure: float = 0.0):
        marked = getattr(self.voice, "render_marked", None)
        if marked is not None:
            return marked(text, dominance=dominance, arousal=arousal, pleasure=pleasure)
        return self.voice.render(text, dominance=dominance, arousal=arousal, pleasure=pleasure), None

    def _close(self, turn: _Turn, said: str) -> None:
        """Store her reply as far as she said it, and wait for that before the next turn."""
        turn.finish = self.worker.finish_turn(said)
        with self._lock:
            turn.stage = "finishing"

    def _clear(self, turn: _Turn) -> None:
        with self._lock:
            if self._turn is turn:
                self._turn = None


def run(device: str | None = None, *, headphones: bool) -> None:   # pragma: no cover - needs devices
    """Her live conversation: devices open, she listens and answers until Ctrl+C."""
    import time

    import app
    from audio_io.capture import Capture
    from audio_io.playback import Playback
    from nyrel.stt.hearing import Hearing
    from nyrel.stt.vad import Decimator, SileroVAD
    from nyrel.stt.whispercpp import WhisperCppTranscriber
    from nyrel.voice.kokoro import KokoroVoice

    if not headphones:
        raise SystemExit("refused: listening with barge-in needs headphones (no echo cancellation)")
    worker, _ = app.build()
    loop = ListeningLoop(worker, Hearing(WhisperCppTranscriber()), SileroVAD(), Decimator(), KokoroVoice(),
                         Playback(), headphones=True)
    capture = Capture(device=device)
    running = threading.Event()
    running.set()

    def turns():
        while running.is_set():
            loop.poll()
            time.sleep(0.02)

    loop.playback.start()
    capture.start()
    threading.Thread(target=turns, name="nyrel-turns", daemon=True).start()
    print("listening (Ctrl+C to stop)", flush=True)
    try:
        while True:
            _, block = capture.read(timeout=2.0)
            loop.feed(block)
    except KeyboardInterrupt:
        pass
    finally:
        running.clear()
        worker.close(timeout=30)
        capture.stop()
        loop.playback.stop()


if __name__ == "__main__":                                  # pragma: no cover
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--headphones", action="store_true", help="required: barge-in needs headphones")
    parser.add_argument("--device", default=None, help="the microphone's name, or part of it")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(arguments.device, headphones=arguments.headphones)
