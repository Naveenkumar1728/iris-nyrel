"""Timing on the delivery path (§14): alignment, silence insertion, lengthening. No engine.

Fixtures set every continuous field explicitly and never to a default, per CLAUDE.md:
a field a fixture never varies is a field a bug can live in unseen.
"""

import numpy as np
import pytest

from nyrel import config
from nyrel.voice import timing
from nyrel.voice.delivery import Word


def word(text, start, end, *, multiplier, hesitation, pre_pausal):
    return Word(text=text, start=start, end=end, surprisal=0.37, onset_entropy=0.61,
                duration_multiplier=multiplier, hesitation_seconds=hesitation,
                pre_pausal_seconds=pre_pausal)


# ── alignment ──────────────────────────────────────────────────────────────

def test_soft_alignment_shares_frames_and_conserves_them():
    frac = np.array([2.3, 1.7, 3.4, 1.2, 2.9])
    A = timing.alignment(frac, soft=True)
    assert np.allclose(A.sum(axis=0), 1.0, atol=1e-5)               # every frame fully owned
    bounds, total = timing.boundaries(frac, soft=True)
    assert np.allclose(A.sum(axis=1), np.diff(bounds), atol=1e-5)    # every id keeps its share
    assert total == A.shape[1]


def test_soft_alignment_moves_where_the_models_rounding_does_not():
    """The dead-zone mechanism, and its removal.

    Nudging one phoneme by a tenth of a frame leaves the rounded alignment byte-
    identical -- no boundary crosses a half frame -- while the fractional alignment
    changes. Measured on Kokoro this was 3 distinct renders of 21 against 21 of 21.
    """
    frac = np.array([2.3, 1.7, 3.2, 1.2, 2.9])
    nudged = frac.copy()
    nudged[2] += 0.1
    assert np.array_equal(timing.alignment(frac, soft=False), timing.alignment(nudged, soft=False))
    assert not np.array_equal(timing.alignment(frac, soft=True), timing.alignment(nudged, soft=True))


def test_hard_alignment_reproduces_round_then_clamp_at_one():
    frac = np.array([0.2, 1.49, 1.51, 3.0])
    bounds, total = timing.boundaries(frac, soft=False)
    assert np.diff(bounds).tolist() == [1, 1, 2, 3]
    assert total == 7


# ── silence insertion ──────────────────────────────────────────────────────

def test_a_zero_length_pause_is_byte_identical_to_no_pause():
    audio = np.sin(np.linspace(0, 400, 12000)).astype(np.float32) * 0.4
    out, placements = timing.insert_silences(audio, [(5210.4, 0.0)])
    assert np.array_equal(out, audio)
    assert placements[0]["samples"] == 0 and placements[0]["fade_depth"] == 0.0


def test_inserted_silence_is_exact_and_its_fade_depth_is_continuous():
    audio = np.sin(np.linspace(0, 400, 12000)).astype(np.float32) * 0.4
    seconds = 0.137
    out, placements = timing.insert_silences(audio, [(5210.4, seconds)])
    p = placements[0]
    assert p["samples"] == round(seconds * config.VOICE_SAMPLE_RATE)
    assert len(out) == len(audio) + p["samples"]
    assert np.max(np.abs(out[p["at_output_sample"]:p["at_output_sample"] + p["samples"]])) == 0.0
    depths = [timing.insert_silences(audio, [(5210.4, s)])[1][0]["fade_depth"]
              for s in np.linspace(0.0, 0.05, 51)]
    assert depths[0] == 0.0 and np.all(np.diff(depths) > 0)
    assert np.max(np.diff(depths)) < 0.1                               # no jump anywhere


# ── schedule ───────────────────────────────────────────────────────────────

# Ids: word 0 = 0,1,2 then ',' (3) then space (4); word 1 = 5,6,7.
IS_SPACE = [False, False, False, False, True, False, False, False]
IS_PUNCT = [False, False, False, True, False, False, False, False]
WORD_OF = [0, 0, 0, 0, 1, 1, 1, 1]


def test_pre_pausal_lengthening_lands_on_the_final_phonemes_and_totals_exactly():
    words = [word("alpha,", 0, 6, multiplier=1.13, hesitation=0.0, pre_pausal=0.21),
             word("beta", 7, 11, multiplier=0.94, hesitation=0.42, pre_pausal=0.0)]
    _, extra, _ = timing.schedule(8, IS_SPACE, IS_PUNCT, WORD_OF, words)
    assert extra[3] == 0.0                                  # punctuation is never lengthened
    assert extra[4] == 0.0                                  # nor is the gap itself
    assert np.all(extra[5:] == 0.0)                         # nor the word after the pause
    assert extra[2] > extra[1] > extra[0] > 0.0             # heaviest at the word's end
    assert extra[:3].sum() == pytest.approx(0.21 / config.VOICE_FRAME_SECONDS)


def test_pre_pausal_lengthening_scales_to_zero_with_the_pause():
    totals = []
    for seconds in (0.2, 0.02, 0.002, 0.0):
        words = [word("alpha,", 0, 6, multiplier=1.13, hesitation=0.0, pre_pausal=seconds),
                 word("beta", 7, 11, multiplier=0.94, hesitation=0.31, pre_pausal=0.0)]
        totals.append(timing.schedule(8, IS_SPACE, IS_PUNCT, WORD_OF, words)[1].sum())
    assert totals == pytest.approx([t / config.VOICE_FRAME_SECONDS for t in (0.2, 0.02, 0.002, 0.0)])


def test_the_hesitation_slot_is_the_space_before_the_word():
    words = [word("alpha,", 0, 6, multiplier=1.13, hesitation=0.0, pre_pausal=0.12),
             word("beta", 7, 11, multiplier=0.94, hesitation=0.24, pre_pausal=0.0)]
    _, _, pauses = timing.schedule(8, IS_SPACE, IS_PUNCT, WORD_OF, words)
    assert pauses == [(4, True, 0.24)]


def test_pace_multipliers_hold_at_word_centres_and_interpolate_between():
    words = [word("alpha,", 0, 6, multiplier=1.3, hesitation=0.0, pre_pausal=0.0),
             word("beta", 7, 11, multiplier=0.8, hesitation=0.0, pre_pausal=0.0)]
    mult, _, _ = timing.schedule(8, IS_SPACE, IS_PUNCT, WORD_OF, words)
    assert mult[0] == pytest.approx(1.3) and mult[7] == pytest.approx(0.8)
    assert np.all(np.diff(mult[1:7]) < 0)                    # smooth between centres, no step
