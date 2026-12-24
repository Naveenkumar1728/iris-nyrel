"""Real listening (LISTEN-A..D, planning session 2026-10-21): his start and end of speaking from
the continuous VAD probability, the loop from microphone blocks to his turn, and barge-in.

Synthetic audio and a scripted VAD, so these run with no device and no model. What reaches her
is checked directly: only `Transcript.spoken`, his words as heard with the engine's annotations
left out (D-ANN).
"""

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from nyrel import config
from nyrel.llm.backend import GenerationAborted
from nyrel.stt.boundary import BoundaryEvent, SpeechBoundary
from nyrel.stt.transcript import HeardWord, Transcript, TranscriptError

CHUNK_S = config.VAD_CHUNK_SAMPLES / config.STT_RATE


def boundary(**kw):
    values = dict(start_level=0.5, stop_level=0.35, start_seconds=3 * CHUNK_S, end_seconds=5 * CHUNK_S)
    values.update(kw)
    return SpeechBoundary(**values)


# ── his start and end of speaking ───────────────────────────────────────────

def test_speech_starts_after_enough_chunks_above_the_start_level_and_names_where_it_began():
    b = boundary()
    events = b.feed([0.1, 0.1, 0.9, 0.9, 0.9, 0.9])
    assert events == [BoundaryEvent("start", chunk=4, first_chunk=2)]
    assert b.speaking


def test_a_blip_shorter_than_the_start_duration_starts_nothing():
    b = boundary()
    assert b.feed([0.9, 0.9, 0.1, 0.9, 0.9, 0.1]) == []
    assert not b.speaking


def test_a_pause_shorter_than_the_end_pause_does_not_end_his_turn():
    b = boundary()
    b.feed([0.9] * 3)
    assert b.feed([0.1] * 4 + [0.9]) == []                       # four quiet chunks, then speech again
    assert b.speaking


def test_his_turn_ends_after_the_end_pause_and_names_his_last_speech_chunk():
    b = boundary()
    b.feed([0.9] * 3)
    events = b.feed([0.9, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert events == [BoundaryEvent("end", chunk=8, first_chunk=3)]
    assert not b.speaking


def test_between_the_two_levels_neither_starts_nor_ends_speech():
    b = boundary()
    assert b.feed([0.4] * 10) == []                              # never above the start level
    b.feed([0.9] * 3)
    assert b.feed([0.4] * 10) == []                              # never below the stop level
    assert b.speaking


def test_fed_chunk_by_chunk_it_decides_exactly_as_fed_at_once():
    probs = [0.1, 0.9, 0.9, 0.9, 0.2, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.8, 0.8, 0.8]
    whole = boundary().feed(probs)
    b, pieces = boundary(), []
    for p in probs:
        pieces.extend(b.feed([p]))
    assert pieces == whole and [e.kind for e in whole] == ["start", "end", "start"]


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan")])
def test_a_probability_outside_0_1_is_refused_not_clamped(bad):
    with pytest.raises(ValueError):
        boundary().feed([0.5, bad])


def test_inconsistent_values_are_refused():
    with pytest.raises(ValueError):
        boundary(stop_level=0.6)                                 # stop above start
    with pytest.raises(ValueError):
        boundary(start_seconds=0.0)
    with pytest.raises(ValueError):
        boundary(end_seconds=-1.0)


def test_production_values_exist_and_are_consistent():
    b = SpeechBoundary()
    assert 0.0 < config.LISTEN_STOP_LEVEL <= config.LISTEN_START_LEVEL < 1.0
    assert b.start_chunks >= 1 and b.end_chunks >= 1


# ── the loop: blocks in, his turn out ──────────────────────────────────────

R = 48000
PER_CHUNK = config.VAD_CHUNK_SAMPLES * (R // config.STT_RATE)      # device samples per VAD chunk


class ScriptedVAD:
    """A VAD whose probability is a function of the audio: loud chunk -> 0.95, quiet -> 0.02."""

    def __init__(self):
        self.pending = np.zeros(0, dtype=np.float32)

    def process(self, samples_16k):
        x = np.concatenate([self.pending, np.asarray(samples_16k, np.float32)])
        n = len(x) // config.VAD_CHUNK_SAMPLES
        out = [0.95 if np.abs(x[k * 512:(k + 1) * 512]).max() > 0.05 else 0.02 for k in range(n)]
        self.pending = x[n * 512:]
        return out


class Decimate:
    def __call__(self, block):
        return np.asarray(block, np.float32).mean(axis=1)[::3]


class FakeHearing:
    def __init__(self, words=("hello", "there"), refuse=False):
        self.calls, self.words, self.refuse = [], words, refuse

    def hear(self, audio, rate):
        self.calls.append((np.array(audio), rate))
        if self.refuse:
            raise TranscriptError("no spoken word")
        heard = tuple(HeardWord(w, 0.9, w.startswith("[")) for w in self.words)
        return Transcript(text=" ".join(self.words), words=heard, audio_seconds=len(audio) / rate, engine="fake")


class FakeWorker:
    def __init__(self):
        self.turns, self.futures, self.aborts, self.finished, self.deferred = [], [], 0, [], []

    def take_turn(self, utterance, amplitude, defer_reply=False):
        self.turns.append((utterance, amplitude))
        self.deferred.append(defer_reply)
        future = Future()
        future.set_running_or_notify_cancel()
        self.futures.append(future)
        return future

    def finish_turn(self, spoken):
        self.finished.append(spoken)
        future = Future()
        future.set_result(None)
        return future

    def abort(self):
        self.aborts += 1
        for future in self.futures:
            if not future.done():
                future.set_exception(GenerationAborted("aborted"))
        return 0.0


class FakeVoice:
    """Each word sounds for exactly 0.1 s, so how far she got is easy to state in a test."""

    def __init__(self, refuse=False):
        self.rendered, self.refuse = [], refuse

    def render_marked(self, text, dominance=0.0, arousal=0.0, pleasure=0.0):
        if self.refuse:
            raise ValueError("no pronunciation for ['Skyscanner']")
        self.rendered.append((text, dominance))
        self.axes = getattr(self, "axes", []) + [(arousal, pleasure)]
        marks, at, end = [], 0.0, 0
        for word in text.split(" "):
            end = text.index(word, end) + len(word)
            at += 0.1
            marks.append((round(at, 6), end))
        return np.zeros(int(round(at * 24000)), np.float32), marks


class FakePlayback:
    def __init__(self):
        self.played, self.flushes, self.busy = [], 0, False
        self.remaining = 0.0
        """Seconds of what was queued that had NOT yet been handed to the device at a flush."""

    def play(self, samples, rate):
        self.played.append(len(samples))
        self.busy = True
        return len(samples) / rate

    @property
    def idle(self):
        return not self.busy

    def flush(self):
        self.flushes += 1
        self.busy = False
        return self.remaining


def result(text="a reply", dominance=0.25, arousal=0.31, pleasure=-0.22):
    """Every axis set, and never to a default (a field fixtures never vary hides its bugs)."""
    return SimpleNamespace(response=text, applied=SimpleNamespace(
        pad=SimpleNamespace(dominance=dominance, arousal=arousal, pleasure=pleasure)))


def blocks(pattern):
    """Device blocks of 80 ms: 's' a loud 300 Hz tone, '.' quiet noise."""
    n = int(0.080 * R)
    rng = np.random.default_rng(0)
    out = []
    for i, c in enumerate(pattern):
        t = (np.arange(n) + i * n) / R
        x = 0.3 * np.sin(2 * np.pi * 300 * t) if c == "s" else 0.001 * rng.standard_normal(n)
        out.append(np.stack([x, x], axis=1).astype(np.float32))
    return out


def loop(**kw):
    from app.listen import ListeningLoop

    parts = dict(worker=FakeWorker(), hearing=FakeHearing(), vad=ScriptedVAD(), decimator=Decimate(),
                 voice=FakeVoice(), playback=FakePlayback(), headphones=True,
                 boundary=boundary(start_seconds=2 * CHUNK_S, end_seconds=8 * CHUNK_S))
    parts.update(kw)
    return ListeningLoop(**parts), parts


def feed(lp, pattern):
    for block in blocks(pattern):
        lp.feed(block)
        lp.poll()


def test_without_headphones_it_refuses_to_listen_for_barge_in():
    from app.listen import ListeningLoop
    with pytest.raises(NotImplementedError, match="headphones"):
        ListeningLoop(worker=FakeWorker(), hearing=FakeHearing(), vad=ScriptedVAD(), decimator=Decimate(),
                      voice=FakeVoice(), playback=FakePlayback(), headphones=False)


def test_one_utterance_becomes_one_turn_with_his_words_and_the_utterance_loudness():
    lp, parts = loop()
    feed(lp, "...sssss" + "." * 6)
    assert len(parts["hearing"].calls) == 1
    audio, rate = parts["hearing"].calls[0]
    assert rate == R and audio.ndim == 2
    assert parts["worker"].turns[0][0] == "hello there"
    assert parts["worker"].turns[0][1] == pytest.approx(float(np.sqrt(np.mean(audio ** 2))))
    # the utterance starts where his speech began and ends after his last speech chunk
    assert len(audio) % PER_CHUNK == 0
    assert 5 * 3840 - PER_CHUNK <= len(audio) <= 5 * 3840 + 2 * PER_CHUNK


def test_a_pause_inside_his_sentence_does_not_split_it():
    lp, parts = loop()
    feed(lp, "..sss..sss" + "." * 6)
    assert len(parts["worker"].turns) == 1


def test_only_his_words_as_heard_reach_her_annotations_left_out():
    lp, parts = loop(hearing=FakeHearing(words=("[BLANK_AUDIO]", "so", "hello")))
    feed(lp, "..sss" + "." * 6)
    assert [t[0] for t in parts["worker"].turns] == ["so hello"]


def test_a_refused_transcript_sends_nothing_and_is_counted():
    lp, parts = loop(hearing=FakeHearing(refuse=True))
    feed(lp, "..sss" + "." * 6)
    assert parts["worker"].turns == [] and lp.refusals == 1


def test_her_reply_is_rendered_with_her_dominance_and_played():
    lp, parts = loop()
    feed(lp, "..sss" + "." * 6)
    parts["worker"].futures[0].set_result(result("a reply", 0.25))
    lp.poll()
    assert parts["voice"].rendered == [("a reply", 0.25)]
    assert parts["playback"].played


def test_her_arousal_and_pleasure_reach_the_voice():
    lp, parts = loop()
    feed(lp, "..sss" + "." * 6)
    parts["worker"].futures[0].set_result(result("a reply", 0.25, arousal=0.43, pleasure=-0.18))
    lp.poll()
    assert parts["voice"].axes == [(0.43, -0.18)]


def test_barge_in_while_she_is_generating_aborts_and_his_new_words_become_the_next_turn():
    lp, parts = loop()
    feed(lp, "..sss" + "." * 6)                                  # his first turn: generating
    assert len(parts["worker"].turns) == 1
    feed(lp, "sss")                                              # he speaks again: barge-in
    assert parts["worker"].aborts == 1 and parts["playback"].flushes == 1
    assert lp.interrupted == 1
    feed(lp, "." * 6)
    assert len(parts["worker"].turns) == 2                       # the new words are his next turn
    assert parts["voice"].rendered == []                         # the aborted reply is never voiced


def test_barge_in_while_she_is_speaking_stops_her_playback():
    lp, parts = loop()
    feed(lp, "..sss" + "." * 6)
    parts["worker"].futures[0].set_result(result())
    lp.poll()
    assert not parts["playback"].idle                            # she is speaking
    feed(lp, "sss")
    assert parts["playback"].flushes == 1 and lp.interrupted == 1


def test_speech_while_she_is_silent_is_not_a_barge_in():
    lp, parts = loop()
    feed(lp, "..sss" + "." * 6)
    parts["worker"].futures[0].set_result(result())
    lp.poll()
    parts["playback"].busy = False                               # she has finished speaking
    feed(lp, "sss")
    assert parts["worker"].aborts == 0 and parts["playback"].flushes == 0 and lp.interrupted == 0


def test_aborted_while_generating_the_loop_asks_for_nothing_more():
    # The orchestrator stores his words itself when her generation is aborted (she had said
    # nothing): the loop sends no finish for that turn, and his new words become the next turn.
    lp, parts = loop()
    feed(lp, "..sss" + "." * 6)
    feed(lp, "sss" + "." * 6)
    assert [t[0] for t in parts["worker"].turns] == ["hello there", "hello there"]
    assert isinstance(parts["worker"].futures[0].exception(), GenerationAborted)
    assert parts["worker"].finished == []


# ── what she said is stored as far as she said it (the lead's decision, 2026-10-22) ─────

def test_every_turn_is_deferred_so_her_reply_is_written_as_far_as_she_said_it():
    lp, parts = loop()
    feed(lp, "..sss" + "." * 6)
    assert parts["worker"].deferred == [True]


def test_a_reply_she_finished_saying_is_stored_whole():
    lp, parts = loop()
    feed(lp, "..sss" + "." * 6)
    parts["worker"].futures[0].set_result(result("the sea was calm today", 0.1))
    lp.poll()
    parts["playback"].busy = False                               # she finished speaking
    lp.poll()
    assert parts["worker"].finished == ["the sea was calm today"]


def test_cut_off_while_speaking_her_reply_is_stored_up_to_the_last_word_she_finished():
    lp, parts = loop()
    feed(lp, "..sss" + "." * 6)
    parts["worker"].futures[0].set_result(result("the sea was calm today", 0.1))   # 0.5 s of voice
    lp.poll()
    parts["playback"].remaining = 0.27                           # 0.23 s had been played
    feed(lp, "sss")                                              # he cuts her off
    assert parts["worker"].finished == ["the sea"]               # "the" ends at 0.1, "sea" at 0.2


def test_stopped_after_her_reply_was_ready_but_before_she_spoke_nothing_of_hers_is_stored():
    lp, parts = loop()
    feed(lp, "..sss" + "." * 6)
    parts["worker"].futures[0].set_result(result("the sea was calm today", 0.1))
    feed(lp, "sss")                                              # before poll voiced it
    lp.poll()
    assert parts["worker"].finished == [""]
    assert parts["voice"].rendered == []


def test_a_reply_her_voice_refused_to_say_is_stored_as_nothing_said():
    lp, parts = loop(voice=FakeVoice(refuse=True))
    feed(lp, "..sss" + "." * 6)
    parts["worker"].futures[0].set_result(result("book it on Skyscanner", 0.1))
    lp.poll()
    assert parts["worker"].finished == [""] and len(lp.failures) == 1


# ── playback can be stopped ────────────────────────────────────────────────

def test_playback_flush_drops_everything_queued():
    from audio_io.playback import Playback
    playback = Playback(reference_seconds=2.0)
    playback._open(48000)
    playback.play(np.full(24000, 0.1, np.float32), 24000)
    assert not playback.idle
    dropped = playback.flush()
    assert dropped == pytest.approx(1.0, abs=1e-3) and playback.idle
