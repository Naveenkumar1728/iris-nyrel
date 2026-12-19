"""Consolidating reward into the emotional pattern (§11, §13).

**A displacement sum, not a credit-weighted mean.** Under signed credit a
weighted mean is unsafe: the denominator can pass through zero and the target
coordinate leaves the space entirely. The update is instead

    Δ = η · Σ(cᵢ · (eᵢ − current)) / Σ|cᵢ|

so a positively-credited item pulls the coordinate toward its emotion, a
negatively-credited one pushes away from it, and the magnitude is bounded by
total *absolute* credit rather than by a signed sum that can vanish. All-zero
credit gives zero displacement as a limit, not a branch.

**The saturating bound is applied at readout, not here — and that is a
correction.** Applying `saturate` to each consolidated result compounds, because
the map is deliberately not idempotent: it has ~4% error at 0.9, so re-applying
it every turn walks the coordinate toward the origin whether or not anything was
learned. Measured: a coordinate at 0.9 subjected to 2000 *zero-credit* — that
is, no-op — consolidations drifted to 0.387. That is a systematic flattening
artifact of the bounding machinery rather than anything the AI experienced, and
it pushes in the same direction as §18.16's early-flatness pressure, which would
have made the two indistinguishable in measurement.

So the unbounded value lives here as a private **accumulator**, and the class
exposes only the bounded **readout** — the canonical coordinate for every other
purpose (see CLAUDE.md). Encapsulating it rather than returning it is deliberate:
with two numbers that could each be called "the emotional coordinate", mixed
consumers would silently make every PAD quantity incomparable, and finding A is
exactly what divergence between two representations of one quantity looks like.

The displacement is computed against the **readout**, since that is the
canonical value for measurement. One consequence to be aware of: the accumulator
can travel far outside the canonical range under sustained repulsion while the
readout saturates, which makes the readout sticky — §18's repulsion and recovery
items are the measurements that catch it.

**Which credit.** `cᵢ` is the item's *accumulated* ledger balance, not the
current turn's share — so what moves the pattern is an item's standing over its
whole history, and an item that has been consistently well-credited keeps
pulling each time it is matched. That recurrence across turns is exactly the
signal §13's Layer 1 watches for.

**Plasticity decays but never reaches zero.** η is monotone decreasing in the
instance's accumulated evidence, asymptoting to a nonzero floor:

    η(E) = floor + (initial − floor) / (1 + E / τ)

A hyperbolic decay — the Robbins–Monro-style reciprocal form, the standard
choice for a step size that must shrink without terminating. Decreasing because
§13's attachment argument requires early interactions to shape personality
disproportionately; making η large early is what turns that claim into a
structural property of the update rather than an assertion about it. The floor
is nonzero because a fully decayed η would freeze the personality, contradicting
the path-dependence the whole design rests on — an instance has to stay capable
of being changed by what happens to it late.

`E` is accumulated absolute credit rather than a turn counter, so plasticity
falls in proportion to how much learning signal has actually flowed, not to how
long the instance has been switched on.
"""

from __future__ import annotations

from typing import Sequence

from nyrel import config
from nyrel.emotion.pad import NEUTRAL, PADCoordinate, saturate


class EmotionalConsolidation:
    """Applies credited experience to an emotional coordinate."""

    def __init__(
        self,
        start: PADCoordinate = NEUTRAL,
        initial: float = config.PLASTICITY_INITIAL,
        floor: float = config.PLASTICITY_FLOOR,
        evidence_scale: float = config.PLASTICITY_EVIDENCE_SCALE,
    ) -> None:
        if not 0.0 <= floor <= initial:
            raise ValueError(
                f"require 0 <= floor <= initial, got floor={floor} initial={initial}"
            )
        if evidence_scale <= 0.0:
            raise ValueError(f"evidence_scale must be positive, got {evidence_scale}")
        self._initial = initial
        self._floor = floor
        self._evidence_scale = evidence_scale
        self._evidence = 0.0
        self._accumulator = start

    @property
    def coordinate(self) -> PADCoordinate:
        """The canonical emotional coordinate — the bounded readout.

        The only view of the accumulator anything outside this class has.
        """
        return saturate(self._accumulator)

    @property
    def evidence(self) -> float:
        """Accumulated absolute credit consolidated so far."""
        return self._evidence

    @property
    def plasticity(self) -> float:
        """Current η. Starts at `initial`, decays toward `floor`, never below it."""
        return self._floor + (self._initial - self._floor) / (
            1.0 + self._evidence / self._evidence_scale
        )

    # ── Serialisation ───────────────────────────────────────────────────────
    # The one sanctioned exception to "nothing outside reads the accumulator":
    # round-tripping it. The exception is narrow and the reason is specific.
    #
    # **The accumulator must persist as the accumulator, never as its readout.**
    # Saving `coordinate` and reloading it as `_accumulator` would apply the
    # saturating map one extra time per restart — which is exactly the
    # compounding this module was rewritten to remove, reintroduced through the
    # save path, where it would present as slow personality flattening across
    # sessions rather than as an obvious bug. The round-trip tests exist to make
    # that regression impossible to land quietly.

    def state_dict(self) -> dict:
        return {
            "accumulator": list(self._accumulator.to_array()),
            "evidence": self._evidence,
            "initial": self._initial,
            "floor": self._floor,
            "evidence_scale": self._evidence_scale,
        }

    @classmethod
    def from_state(cls, state: dict) -> "EmotionalConsolidation":
        consolidation = cls(
            start=PADCoordinate.from_array(state["accumulator"]),
            initial=state["initial"],
            floor=state["floor"],
            evidence_scale=state["evidence_scale"],
        )
        consolidation._evidence = float(state["evidence"])
        return consolidation

    def consolidate(
        self, credited: Sequence[tuple[float, PADCoordinate]]
    ) -> PADCoordinate:
        """Apply `credited` experience and return the new bounded readout.

        Args:
            credited: (signed accumulated credit, that item's emotion) pairs.
        """
        current = self.coordinate  # readout: the canonical value to measure from
        total_absolute = sum(abs(credit) for credit, _ in credited)

        displacement = PADCoordinate(0.0, 0.0, 0.0)
        for credit, emotion in credited:
            displacement = displacement + (emotion - current) * credit

        # Zero total credit leaves the accumulator exactly where it was: the
        # numerator is zero too, so this is the limit rather than a guarded case.
        scaled = displacement * (
            self.plasticity / (total_absolute + config.REWARD_SCALE_EPSILON)
        )

        self._evidence += total_absolute
        self._accumulator = self._accumulator + scaled
        return self.coordinate
