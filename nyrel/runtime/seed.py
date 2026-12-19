"""The fabricated seed (§15).

**RER-only, and that is the whole constraint.** The seed compresses developmental
*time*, not developmental *content*. Hand-authoring memories, opinions or
preferences would mean the team authored the personality, which is the one thing
the individuality claim cannot survive. What is here is a handful of generic,
pre-logical stimulus-response leanings — a newborn's reflexes — and nothing else.
The substrate and every pattern store start genuinely empty.

**Two reflexes, both on the arousal axis alone:**

1. **High amplitude → mild arousal spike** — §15's own example.
2. **Unfamiliarity → arousal increase** — the orienting response, implemented in
   §8's novelty emotion rather than here, since it needs the match confidence.

Neither says anything about what the AI should find *pleasant* or feel *dominant*
about, which is where authored personality would actually begin. Pleasure and
dominance are earned.

**The starting coordinate is jittered rather than fixed**, so individuality
begins diverging between instances at t=0, before any conversation. The jitter
magnitude is a calibration value, not a design decision — it sets how far apart
two fresh instances start, and nothing about the design depends on the number.

The amplitude reflex normalises against a *measured* running scale rather than a
hand-set loudness threshold: "very high amplitude" can only mean high relative to
what this instance has actually heard, and an absolute threshold would be a guess
about microphones rather than a fact about the AI.
"""

from __future__ import annotations

import math

import numpy as np

from nyrel import config
from nyrel.emotion.pad import PADCoordinate
from nyrel.qc.delta import RunningScale


def jittered_start(rng: np.random.Generator) -> PADCoordinate:
    """A fresh instance's starting coordinate — near neutral, not exactly it."""
    return PADCoordinate.from_array(rng.normal(0.0, config.SEED_JITTER, 3))


class AmplitudeReflex:
    """High amplitude raises arousal, relative to what this instance has heard.

    Saturating in the ratio, so it is a *spike* rather than an unbounded push,
    and zero when amplitude sits at the instance's own typical level. Holding a
    measured scale makes it stateful, which is why it is an object rather than a
    function.
    """

    def __init__(self, gain: float = config.SEED_AMPLITUDE_GAIN) -> None:
        self._gain = gain
        self._scale = RunningScale(1, config.QC_SCALE_EMA_ALPHA)

    # What she has heard is earned state: the scale persists with her (L5). The gain is a
    # setting, not state, and is taken from the constructor.
    def state_dict(self) -> dict:
        return {"scale": self._scale.state_dict()}

    @classmethod
    def from_state(cls, state: dict, gain: float = config.SEED_AMPLITUDE_GAIN) -> "AmplitudeReflex":
        reflex = cls(gain)
        reflex._scale = RunningScale.from_state(state["scale"])
        return reflex

    def arousal_increment(self, amplitude: float, *, update: bool = True) -> float:
        if not math.isfinite(amplitude) or amplitude < 0.0:
            raise ValueError(f"amplitude must be finite and non-negative, got {amplitude}")
        scale = (
            self._scale.observe([amplitude])
            if update
            else self._scale.scale_for([amplitude])
        )
        typical = float(scale[0]) + config.QC_SCALE_EPSILON
        excess = max(0.0, amplitude - typical) / typical
        return self._gain * (excess / (1.0 + excess))
