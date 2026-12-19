"""QC Loop delta computation (§10).

The distance between the memory-emotion state before and after something
happened. §10 calls the log of these the system's functional "proof of
consciousness," which sets the standard the computation has to meet: the number
has to reflect what actually changed, not the machinery doing the measuring.

**Normalisation is measured, not hand-picked.** The state vector concatenates
quantities that are not natively commensurable — PAD coordinates, a folded
content signature and a mean self-referentiality — so a raw norm across them
would let whichever component happens to have the largest natural scale
dominate, and hand-weighting them would let a design-time guess decide what
counts as a large state change. Each component is instead divided by its own
measured scale. Same measured-not-decided principle the convergence threshold
rests on.

**Scale is mean absolute delta, not standard deviation.** Standard deviation was
the original choice and was wrong for a reason measurement caught rather than
review: a component that changes by the *same* amount every step has zero
variance forever, so dividing by its standard deviation divides by the epsilon
guard indefinitely. The state vector's self-referentiality component did exactly
this while it carried the *cumulative* mass, whose increment is near-constant
whenever weights are steady, and it swamped every other component at ~1e11.
It now carries the mean instead (§18.88, `substrate/store.py`), so that
particular component no longer has a constant step — but the argument for mean
absolute delta is unchanged and does not depend on it: mean absolute delta is
zero only when a component has genuinely never moved, and in that case the
numerator is zero too.

**The current observation is included in its own scale.** This is what makes the
first observation resolve as a limit rather than a special case: at t=1 the
bias-corrected scale equals the observation itself, so the normalised value is
exactly 1.0 with no branch anywhere. An excursion is therefore always measured
against a scale it has already contributed to, which is what bounds it — see
below.

**Bounded, and where that bound lands.** Because the observation appears in its
own denominator, a single component's normalised value cannot exceed
`(1 - (1-alpha)^t) / alpha`, rising from 1.0 at the first observation toward
`1/alpha`. This is a real ceiling on how surprising any one component can
register as, and it is the reason this construction needed checking against §16
before being built on. It does not constrain Direction B: interruption's
"maximal prediction-error signal" is a PAD-space distance in the reward layer
(§11), computed against a predicted coordinate, not a QC state-delta magnitude —
different metric, different quantity, no shared ceiling. What the bound does
constrain is how far apart two *extreme* QC deltas can register from each other,
which matters for the delta log's expressiveness at the tail, not for
interruption handling.

**Update ordering.** `update=False` computes the scale a delta would be measured
against without persisting it, so intra-turn probes (see §7's write-ordering
resolution) do not contaminate the running measurement of what is normal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nyrel import config
from nyrel.substrate.store import (
    CONTENT_SIGNATURE_DIMENSIONS,
    STATE_DIMENSIONS,
    SubstrateSnapshot,
)

CONTENT_COMPONENTS = slice(-CONTENT_SIGNATURE_DIMENSIONS, None)
"""Where the content signature sits in the flattened state vector — the tail."""


def content_moved(raw: np.ndarray) -> bool:
    """Did this delta carry any contribution from what was written?

    **The algebraic condition, which is what makes this robust rather than
    empirically lucky.** The content signature is a recency-weighted mean of
    folded content vectors, so writing `v` at the newest recency weight leaves
    it unchanged *exactly when `v` equals the current signature* — that is, when
    the new content already **is** the store's mean, not merely close to it.

    Two consequences follow, and they are the reason this is a structural test
    rather than a threshold. A store holding zero or one distinct folded vector
    satisfies that trivially, which is the genesis cold-start window where
    §18.27's degenerate loop lives. A store holding any real variety cannot
    satisfy it, because the mean of several distinct vectors is not any one of
    them — so a mature store cannot be flagged however repetitive it becomes.
    **The sensitivity matches where the pathology is by construction.**

    Measured, confirming both halves: Micro-AI #3 re-emitting byte-identical
    text on a varied store gave shifts of 4.90e-02 decaying to 1.02e-06 across
    400 ticks and never reached zero, while identical genesis text on an empty
    store gave exactly 0.0 on its second pass. Repeated identical *user*
    utterances behaved the same way — 7.13e-01 down to 1.28e-02, no zeros.

    **Known limitation, and it belongs to the encoder rather than to this
    test.** The signature is hash-folded to `CONTENT_SIGNATURE_DIMENSIONS`, so
    two texts that differ to a reader can still collide. The example this
    docstring used to give — `"reading 1."` against `"reading 2."` — no longer
    does: §18.72's token-pattern fix made numerals and single characters
    content, and those two now encode distinctly. What remains is the folding
    itself, plus — under the hashing encoder — the lexical ceiling (§18.15),
    which reads a paraphrase as entirely new content. The embedding encoder
    lifts that ceiling but not the folding. When texts do collide, the
    substrate genuinely did not change *as the system represents content*, so
    reporting no movement is accurate about the system's own state.
    The blind spot is in what the encoder can see, and it narrows automatically
    behind the `ContentEncoder` seam as that improves, with nothing here to
    revisit.
    """
    return bool(np.any(np.asarray(raw)[CONTENT_COMPONENTS] != 0.0))


class RunningScale:
    """Per-component mean absolute delta, as a bias-corrected EMA.

    Online and single-pass: the QC Loop runs for the life of the instance, so
    accumulating every delta to recompute a scale is not an option. Exponential
    rather than cumulative so the scale keeps tracking the instance as its
    personality drifts, for the same reason §10's state centroids are recency
    weighted rather than all-time.

    The bias correction is what removes the need for a cold-start branch. A
    plain EMA seeded at zero would read `alpha * |delta|` after one observation
    and normalise it to `1/alpha`; dividing by `1 - (1-alpha)^t` cancels that
    startup bias exactly, so the first observation's scale is its own magnitude
    and normalises to 1.0. Standard practice (it is Adam's bias correction), and
    here it is doing genuine work rather than decoration.
    """

    def __init__(
        self,
        dimensions: int = STATE_DIMENSIONS,
        alpha: float = config.QC_SCALE_EMA_ALPHA,
    ) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self._smoothed = np.zeros(dimensions, dtype=float)
        self._count = 0
        self._alpha = alpha

    @property
    def count(self) -> int:
        return self._count

    @property
    def ceiling(self) -> float:
        """Largest value a single component's normalised delta can take right now.

        Rises from 1.0 at the first observation toward `1/alpha`. Exposed
        because it is a property of the construction worth being able to check
        against, not an implementation detail to discover empirically.
        """
        return (1.0 - (1.0 - self._alpha) ** (self._count + 1)) / self._alpha

    def _advance(self, vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        smoothed = self._alpha * np.abs(vector) + (1.0 - self._alpha) * self._smoothed
        correction = 1.0 - (1.0 - self._alpha) ** (self._count + 1)
        return smoothed, smoothed / correction

    @property
    def current(self) -> np.ndarray:
        """The scale as it stands, without folding in a new observation.

        Distinct from `scale_for`, which answers "what would this observation be
        measured against" and therefore includes it. Readers that only want to
        know the present typical magnitude want this one.

        Zero before any observation — there is no measured scale yet, and that
        is a structural fact about having no data rather than a threshold.
        """
        if self._count == 0:
            return np.zeros_like(self._smoothed)
        correction = 1.0 - (1.0 - self._alpha) ** self._count
        return self._smoothed / correction

    def scale_for(self, vector: np.ndarray) -> np.ndarray:
        """The scale this vector would be measured against, without persisting it."""
        return self._advance(vector)[1]

    def observe(self, vector: np.ndarray) -> np.ndarray:
        """Fold `vector` into the scale and return the scale including it."""
        smoothed, corrected = self._advance(vector)
        self._smoothed = smoothed
        self._count += 1
        return corrected

    # ── Serialisation ───────────────────────────────────────────────────────
    # A measured scale is earned state: it encodes what this instance's typical
    # movement actually is, and nothing can reconstruct it from the substrate.

    def state_dict(self) -> dict:
        return {
            "smoothed": [float(value) for value in self._smoothed],
            "count": self._count,
            "alpha": self._alpha,
        }

    @classmethod
    def from_state(cls, state: dict) -> "RunningScale":
        scale = cls(len(state["smoothed"]), state["alpha"])
        scale._smoothed = np.array(state["smoothed"], dtype=float)
        scale._count = state["count"]
        return scale


@dataclass(frozen=True, slots=True)
class StateDelta:
    """One measured state change."""

    raw: np.ndarray
    """Per-component change, in the components' own units. Kept because §18's
    calibration passes need to be able to re-normalise historical deltas
    without re-running the instance."""

    normalized: np.ndarray
    """Per-component change in units of that component's own typical movement."""

    magnitude: float
    """Euclidean norm of the normalised vector — the single number §10 logs.

    Euclidean because this is a distance in a space whose axes have been made
    commensurable; cosine would be meaningless here, since the whole question is
    how far the state moved, not which direction it moved in.
    """

    @property
    def content_moved(self) -> bool:
        """Whether this delta carries any content contribution. See `content_moved`."""
        return content_moved(self.raw)

    @property
    def raw_magnitude(self) -> float:
        """Euclidean norm of the *un-normalised* change.

        What §10's convergence check compares, and only that. A self-normalised
        magnitude has the trend divided out of it before any ratio is formed —
        measured, raw fell three orders of magnitude across a settling genesis
        run while the normalised magnitude sat at ~1.004 — so no baseline
        horizon can recover a trend from it. Everything else keeps the
        normalised magnitude, which is what makes heterogeneous components
        comparable in the first place.
        """
        return float(np.linalg.norm(self.raw))


class DeltaMeter:
    """Computes deltas and maintains the scales they are measured against."""

    def __init__(
        self,
        dimensions: int = STATE_DIMENSIONS,
        alpha: float = config.QC_SCALE_EMA_ALPHA,
    ) -> None:
        self._dimensions = dimensions
        self._scale = RunningScale(dimensions, alpha)

    # The measured scale is earned state (see `RunningScale`): it persists with her (L5).
    def state_dict(self) -> dict:
        return {"dimensions": self._dimensions, "scale": self._scale.state_dict()}

    @classmethod
    def from_state(cls, state: dict) -> "DeltaMeter":
        meter = cls(state["dimensions"])
        meter._scale = RunningScale.from_state(state["scale"])
        if len(meter._scale.current) != meter._dimensions:
            raise ValueError(f"a saved delta scale of {len(meter._scale.current)} components "
                             f"does not fit a {meter._dimensions}-component state; refused")
        return meter

    @property
    def observation_count(self) -> int:
        return self._scale.count

    @property
    def ceiling(self) -> float:
        """Current per-component bound on a normalised delta. See `RunningScale`."""
        return self._scale.ceiling

    def measure(
        self,
        before: SubstrateSnapshot,
        after: SubstrateSnapshot,
        *,
        update: bool = True,
    ) -> StateDelta:
        """Measure the change from `before` to `after`.

        Args:
            update: whether to fold this observation into the running scale.
                False for intra-turn probes, which must not contaminate the
                running measurement of what is normal.
        """
        raw = after.to_array() - before.to_array()
        if raw.shape != (self._dimensions,):
            raise ValueError(
                f"expected a {self._dimensions}-dimensional state, got {raw.shape}"
            )

        scale = self._scale.observe(raw) if update else self._scale.scale_for(raw)
        normalized = raw / (scale + config.QC_SCALE_EPSILON)
        magnitude = float(np.linalg.norm(normalized))

        return StateDelta(raw=raw, normalized=normalized, magnitude=magnitude)
