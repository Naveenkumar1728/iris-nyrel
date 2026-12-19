"""Delivery controls from the model's own confidence (§14 and the addition beyond it). No engine.

The trace is obviously synthetic: placeholder words, and confidence values set
explicitly and varied, never left at a default.
"""

import numpy as np
import pytest

from nyrel import config
from nyrel.voice import delivery


def trace(entropy=(0.9, 0.2, 1.7, 0.05), logprob=(-0.03, -1.1, -0.4, -0.002)):
    tokens = ["alpha", " beta", " gamma", " delta"]
    reply = "".join(tokens) + '\n{"pleasure": 0.1, "arousal": 0.2, "dominance": 0.3}'
    tokens = tokens + ['\n{"pleasure": 0.1, "arousal": 0.2, "dominance": 0.3}']
    return {"reply": reply, "spoken_text": "alpha beta gamma delta", "tokens": tokens,
            "logprob_chosen": list(logprob) + [-0.001], "entropy_nats": list(entropy) + [0.002]}


def test_pace_is_zero_mean_within_the_utterance():
    """The utterance's mean pace belongs to arousal (§14); this channel may not move it."""
    words = delivery.words_from_trace(trace())
    logs = np.log([w.duration_multiplier for w in words])
    assert abs(logs.mean()) < 1e-12
    assert logs.std() > 0.05                                    # and it does vary


def test_hesitation_is_k_times_entropy_squared_and_zero_before_the_first_word():
    words = delivery.words_from_trace(trace())
    assert words[0].hesitation_seconds == 0.0
    for w, h in zip(words[1:], (0.2, 1.7, 0.05)):
        assert w.hesitation_seconds == pytest.approx(config.VOICE_K_PAUSE * h ** 2)


def test_hesitation_is_continuous_down_to_a_certain_model():
    values = [delivery.words_from_trace(trace(entropy=(0.9, h, 1.7, 0.05)))[1].hesitation_seconds
              for h in np.linspace(0.0, 0.3, 31)]
    assert values[0] == 0.0 and np.all(np.diff(values) > 0)


def test_pre_pausal_lengthening_follows_the_next_hesitation_and_vanishes_with_it():
    words = delivery.words_from_trace(trace())
    for here, after in zip(words, words[1:]):
        assert here.pre_pausal_seconds == pytest.approx(config.VOICE_PRE_PAUSAL_RATIO * after.hesitation_seconds)
    assert words[-1].pre_pausal_seconds == 0.0
    near_zero = delivery.words_from_trace(trace(entropy=(0.9, 1e-6, 1.7, 0.05)))
    assert near_zero[0].pre_pausal_seconds == pytest.approx(0.0, abs=1e-12)


def test_flat_turns_every_variation_off():
    for w in delivery.flat(delivery.words_from_trace(trace())):
        assert (w.duration_multiplier, w.hesitation_seconds, w.pre_pausal_seconds) == (1.0, 0.0, 0.0)


@pytest.mark.parametrize("broken", ["lengths", "substring", "concatenation"])
def test_a_trace_that_does_not_match_its_text_is_refused(broken):
    t = trace()
    if broken == "lengths":
        t["entropy_nats"] = t["entropy_nats"][:-1]
    elif broken == "substring":
        t["spoken_text"] = "alpha beta epsilon"
    else:
        t["tokens"] = t["tokens"][1:]
        t["logprob_chosen"] = t["logprob_chosen"][1:]
        t["entropy_nats"] = t["entropy_nats"][1:]
    with pytest.raises(ValueError):
        delivery.words_from_trace(t)


def test_dominance_pitch_is_continuous_zero_at_neutral_and_refused_outside_the_cube():
    values = [delivery.dominance_semitones(d) for d in np.linspace(-1.0, 1.0, 201)]
    assert delivery.dominance_semitones(0.0) == 0.0
    assert np.all(np.diff(values) < 0)
    assert values[0] == pytest.approx(config.VOICE_DOMINANCE_SEMITONES)
    for outside in (1.0001, -1.0001):
        with pytest.raises(ValueError):
            delivery.dominance_semitones(outside)
