"""The hearing seam (§16): validation, refusal counting, token-to-word grouping, VAD plumbing.

No engine is loaded. Transcripts, tokens and model outputs are synthetic placeholders with
their continuous fields set explicitly.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from nyrel import config
from nyrel.stt.hearing import Hearing, to_engine_rate
from nyrel.stt.transcript import HeardWord, Transcript, TranscriptError, is_annotation, validate
from nyrel.stt.vad import Decimator, SileroVAD, VADError
from nyrel.stt.whispercpp import WhisperCppTranscriber


def transcript(text, words):
    return Transcript(text=text, words=tuple(HeardWord(t, c, is_annotation(t)) for t, c in words),
                      audio_seconds=1.7, engine="placeholder")


# ── validation ─────────────────────────────────────────────────────────────

def test_a_transcript_with_speech_passes():
    t = transcript("alpha beta.", [("alpha", 0.91), ("beta.", 0.47)])
    assert validate(t) is t


@pytest.mark.parametrize("text, words, match", [
    ("", [], "no text"),
    ("   ", [], "no text"),
    ("[BLANK_AUDIO]", [("[BLANK_AUDIO]", 0.73)], "no spoken word"),
    ("alpha beta", [("alpha", 1.2), ("beta", 0.4)], "outside"),
    ("alpha beta", [("alpha", math.nan), ("beta", 0.4)], "non-finite"),
    ("alpha beta", [("alpha", 0.8), ("gamma", 0.4)], "do not reproduce"),
])
def test_a_transcript_without_usable_speech_is_refused_not_repaired(text, words, match):
    with pytest.raises(TranscriptError, match=match):
        validate(transcript(text, words))


def test_an_annotation_is_marked_not_removed():
    t = validate(transcript("(music) alpha", [("(music)", 0.66), ("alpha", 0.88)]))
    assert [w.annotation for w in t.words] == [True, False]
    assert [w.text for w in t.words] == ["(music)", "alpha"]


# ── the system's side of the seam ──────────────────────────────────────────

class Scripted:
    streams = False
    word_confidence = True

    def __init__(self, *results):
        self.results = list(results)
        self.seen = []

    def transcribe(self, audio, rate):
        self.seen.append((len(audio), rate))
        return self.results.pop(0)


def test_hearing_refuses_an_engine_without_word_confidence():
    engine = Scripted()
    engine.word_confidence = False
    with pytest.raises(TranscriptError, match="per-word confidence"):
        Hearing(engine)


def test_refusals_are_counted_by_kind_and_still_raised():
    engine = Scripted(transcript("", []), transcript("[BLANK_AUDIO]", [("[BLANK_AUDIO]", 0.52)]),
                      transcript("alpha", [("alpha", 0.83)]))
    hearing = Hearing(engine)
    audio = np.full((48000, 2), 0.01, dtype=np.float32)
    for _ in range(2):
        with pytest.raises(TranscriptError):
            hearing.hear(audio, 48000)
    assert hearing.hear(audio, 48000).text == "alpha"
    assert hearing.refusals_by_kind == {"empty": 1, "non_speech": 1}
    assert engine.seen[0] == (16000, config.STT_RATE)


def test_device_audio_converts_to_the_engine_rate_and_bad_audio_is_refused():
    stereo = np.random.default_rng(2).uniform(-0.5, 0.5, (48000, 2)).astype(np.float32)
    assert to_engine_rate(stereo, 48000).shape == (16000,)
    with pytest.raises(TranscriptError):
        to_engine_rate(np.array([0.1, np.inf, 0.0]), 16000)
    with pytest.raises(TranscriptError, match="full scale"):
        to_engine_rate(np.array([0.1, 1.5, 0.0]), 16000)


# ── whisper.cpp: tokens grouped into words, from the engine's own probabilities ─

class FakeWhisper:
    """The binding surface the adapter reads, holding a scripted decode."""

    EOT = 50256

    def __init__(self, segments):
        self.segments = segments            # [[(token_id, bytes, p), ...], ...]

    def whisper_token_eot(self, ctx):
        return self.EOT

    def whisper_full_n_segments(self, ctx):
        return len(self.segments)

    def whisper_full_n_tokens(self, ctx, i):
        return len(self.segments[i])

    def whisper_full_get_token_id(self, ctx, i, j):
        return self.segments[i][j][0]

    def whisper_token_to_bytes(self, ctx, token):
        return next(b for seg in self.segments for t, b, _ in seg if t == token)

    def whisper_full_get_token_p(self, ctx, i, j):
        return self.segments[i][j][2]


def adapter(segments, text):
    engine = WhisperCppTranscriber.__new__(WhisperCppTranscriber)
    engine._pw = FakeWhisper(segments)
    engine.name = "whisper.cpp placeholder"
    engine._model = SimpleNamespace(_ctx=object(),
                                    transcribe=lambda audio: [SimpleNamespace(text=text)])
    return engine


def test_tokens_group_into_words_with_the_geometric_mean_of_their_probabilities():
    e_acute = "é".encode("utf-8")
    segments = [[(50258, b"<|startoftranscript|>", 0.99),       # special: skipped
                 (10, b" caf", 0.81), (11, e_acute[:1], 0.64), (12, e_acute[1:], 0.9),
                 (13, b" alpha", 0.37), (14, b",", 0.95)],
                [(15, b"beta", 0.58)]]                             # a new segment opens a word
    engine = adapter(segments, "café alpha, beta")
    t = validate(engine.transcribe(np.zeros(16000, dtype=np.float32), 16000))
    assert [w.text for w in t.words] == ["café", "alpha,", "beta"]
    assert t.words[0].confidence == pytest.approx((0.81 * 0.64 * 0.9) ** (1 / 3))
    assert t.words[1].confidence == pytest.approx((0.37 * 0.95) ** 0.5)
    assert t.words[2].confidence == pytest.approx(0.58)


def test_a_zero_probability_gives_zero_and_a_negative_one_is_refused():
    zero = adapter([[(10, b" alpha", 0.0), (11, b"beta", 0.7)]], "alphabeta")
    assert zero.transcribe(np.zeros(16000, dtype=np.float32), 16000).words[0].confidence == 0.0
    negative = adapter([[(10, b" alpha", -0.2)]], "alpha")
    with pytest.raises(TranscriptError, match="non-finite"):
        validate(negative.transcribe(np.zeros(16000, dtype=np.float32), 16000))


def test_the_wrong_input_rate_is_refused():
    engine = adapter([[(10, b" alpha", 0.8)]], "alpha")
    with pytest.raises(ValueError):
        engine.transcribe(np.zeros(48000, dtype=np.float32), 48000)


# ── VAD plumbing ───────────────────────────────────────────────────────────

def test_block_by_block_decimation_equals_decimating_the_whole_signal():
    rng = np.random.default_rng(8)
    signal = rng.normal(0, 0.1, 48000 * 2)
    whole = Decimator()(signal)
    streamed = Decimator()
    at, pieces = 0, []
    for size in [3840, 1001, 3840, 7, 3840, 5000] * 20:           # uneven blocks: the phase must carry
        if at >= len(signal):
            break
        pieces.append(streamed(signal[at:at + size]))
        at += size
    assert np.allclose(np.concatenate(pieces), whole, atol=1e-6)


class FakeSession:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.inputs = []

    def run(self, _names, feed):
        self.inputs.append({k: np.array(v, copy=True) for k, v in feed.items()})
        return np.array([[self.outputs.pop(0)]], dtype=np.float32), feed["state"] + 1


def vad_with(outputs):
    vad = SileroVAD.__new__(SileroVAD)
    vad._session = FakeSession(outputs)
    vad._rate = np.array(16000, dtype=np.int64)
    vad.reset()
    return vad


def test_the_vad_feeds_512_samples_with_64_of_context_and_carries_its_state():
    vad = vad_with([0.12, 0.87])
    audio = np.arange(1300, dtype=np.float32) / 1300
    assert vad.process(audio) == [pytest.approx(0.12), pytest.approx(0.87)]
    first, second = vad._session.inputs
    assert first["input"].shape == (1, 576) and np.all(first["input"][0, :64] == 0)
    assert np.array_equal(second["input"][0, :64], audio[448:512])     # previous chunk's tail
    assert np.all(second["state"] == 1)                                 # state carried
    assert len(vad._pending) == 1300 - 1024


def test_a_probability_outside_zero_to_one_is_refused_not_clamped():
    vad = vad_with([1.3])
    with pytest.raises(VADError, match="outside"):
        vad.process(np.zeros(512, dtype=np.float32))


def test_an_unknown_model_file_is_refused(tmp_path):
    fake = tmp_path / "silero_vad.onnx"
    fake.write_bytes(b"not the model")
    with pytest.raises(VADError, match="SHA-256"):
        SileroVAD(fake)
