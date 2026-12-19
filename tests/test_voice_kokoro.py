"""Kokoro as the engine, against the real engine. Skipped where Kokoro is not installed.

Every render is seeded: Kokoro's vocoder draws random numbers per call, so an unseeded
comparison compares noise. Text is a synthetic placeholder sentence.
"""

import hashlib

import numpy as np
import pytest

pytest.importorskip("misaki")

import sys  # noqa: E402

from nyrel import config  # noqa: E402
from nyrel.voice import delivery  # noqa: E402
from nyrel.voice.kokoro import KokoroVoice, VoiceError  # noqa: E402

SEED = 20260914
TEXT = "The placeholder sentence waits here, and then it carries on to the end."


@pytest.fixture(scope="module")
def voice():
    return KokoroVoice()


def words_for(text, hesitation_before, pre_pausal_ratio):
    """Synthetic delivery: one hesitation before `hesitation_before`, lengthening before it."""
    import re
    spans = [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    out = []
    for i, (t, s, e) in enumerate(spans):
        h = 0.35 if t == hesitation_before else 0.0
        nxt = 0.35 if i + 1 < len(spans) and spans[i + 1][0] == hesitation_before else 0.0
        out.append(delivery.Word(t, s, e, 0.29, 0.44, 1.0, h, pre_pausal_ratio * nxt))
    return out


def test_no_gpl_component_is_imported_by_the_voice_layer(voice):
    """The lead's licensing ruling, enforced rather than remembered.

    The `kokoro` package imports phonemizer and espeak-ng (GPL-3.0) in its __init__, so
    the model definition is vendored and misaki is called with no espeak fallback. If
    any of these modules is ever loaded by constructing and using the voice, the GPL-free
    route has been lost.
    """
    voice.render("A short check of the import chain.", seed=SEED)
    loaded = [m for m in ("kokoro", "phonemizer", "espeakng_loader", "misaki.espeak") if m in sys.modules]
    assert loaded == []


def test_the_render_path_is_byte_identical_to_kokoros_own_forward(voice):
    assert voice.fidelity(TEXT, SEED)["identical"]


def test_pre_pausal_lengthening_is_voiced_and_the_gap_stays_silent(voice):
    """The distinction the pause fix rests on, verified rather than assumed.

    Frames added to the GAP render as a drawl (v6). Frames added to the preceding
    word's final phonemes should render as the word itself, voiced -- and the
    hesitation after them must still be exact silence.
    """
    audio, info = voice.render(TEXT, words=words_for(TEXT, "and", 0.5), seed=SEED, return_info=True)
    extra = np.array(info["extra_frames"])
    lengthened = np.nonzero(extra > 0)[0]
    assert len(lengthened) > 0
    assert not any(info["is_space"][k] or info["is_punct"][k] for k in lengthened)
    bounds = np.array(info["bounds"])
    F0 = info["F0"]                                   # two F0 frames per alignment frame
    start, end = bounds[lengthened.min() + 1], bounds[lengthened.max() + 2]
    region = F0[int(2 * start):int(2 * end)]
    assert np.median(region) > 60.0                   # voiced: the model predicts pitch there
    pause = info["pauses"][0]
    gap = audio[pause["at_output_sample"]:pause["at_output_sample"] + pause["samples"]]
    assert pause["samples"] > 0 and np.max(np.abs(gap)) == 0.0


def test_dominance_scales_the_models_f0_and_no_step_of_a_ramp_renders_identically(voice):
    neutral = voice.render(TEXT, seed=SEED, return_info=True)[1]["F0"]
    hashes = []
    for d in np.linspace(-1.0, 1.0, 11):
        audio, info = voice.render(TEXT, dominance=float(d), seed=SEED, return_info=True)
        ratio = np.median(info["F0"][neutral > 60] / neutral[neutral > 60])
        assert ratio == pytest.approx(2 ** (delivery.dominance_semitones(float(d)) / 12), rel=1e-4)
        hashes.append(hashlib.sha256(audio.tobytes()).hexdigest())
    assert len(set(hashes)) == len(hashes)


def test_refusals(voice):
    with pytest.raises(ValueError):
        voice.render(TEXT, dominance=1.2, seed=SEED)
    with pytest.raises(VoiceError):
        KokoroVoice(voice="am_michael")
    assert config.VOICE_KOKORO_VOICE in config.VOICE_KOKORO_VOICES
