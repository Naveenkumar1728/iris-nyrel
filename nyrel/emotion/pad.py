"""PAD — the continuous 3-axis emotion coordinate (§8).

Pleasure, Arousal, Dominance. Core computation always operates on these raw
continuous coordinates and never snaps them to a named label; the AI is
expected to accumulate coordinates that have no human name at all, unique to
its own history, and discretising anywhere in the pipeline would make that
property invisible.

**Distance is Euclidean here, deliberately.** The architecture doc's blanket
reference to "cosine similarity/distance math" is imprecise for this space:
cosine discards magnitude, but in PAD magnitude *is* emotional intensity, so
mild contentment and euphoria would score as identical. Two concrete
consequences: §13's reward ceilings are intensity ceilings and 7DS could not
function under a metric blind to intensity, and §11's prediction error is a
PAD-space distance. Cosine remains correct for the high-dimensional ESVC
vectors in §8 — it is simply the wrong metric for a bounded 3-axis coordinate.
No cosine helper is provided in this module, so reaching for one is an obvious
import from elsewhere rather than an easy mistake.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from nyrel import config


@dataclass(frozen=True, slots=True)
class PADCoordinate:
    """A point in continuous Pleasure-Arousal-Dominance space.

    Immutable: an emotional state is replaced by a newly computed one rather
    than mutated in place, which keeps a before/after pair available for the QC
    Loop's delta at every point a state changes (§10).
    """

    pleasure: float
    arousal: float
    dominance: float

    def to_array(self) -> np.ndarray:
        return np.array([self.pleasure, self.arousal, self.dominance], dtype=float)

    @classmethod
    def from_array(cls, values: Sequence[float]) -> "PADCoordinate":
        array = np.asarray(values, dtype=float)
        if array.shape != (3,):
            raise ValueError(f"PAD requires exactly 3 axes, got shape {array.shape}")
        return cls(float(array[0]), float(array[1]), float(array[2]))

    def distance_to(self, other: "PADCoordinate") -> float:
        """Euclidean distance. The system's PAD-space metric — see module docstring."""
        return float(np.linalg.norm(self.to_array() - other.to_array()))

    def intensity(self) -> float:
        """Distance from neutral — how strongly felt, independent of which emotion.

        This is the quantity §13's reward ceilings bound, and the reason the
        PAD metric has to be magnitude-sensitive.
        """
        return float(np.linalg.norm(self.to_array()))

    def blend(self, other: "PADCoordinate", weight: float) -> "PADCoordinate":
        """Continuous interpolation toward `other`, `weight` in [0, 1].

        The mechanism behind §8's applied emotion: a blend of the best-matching
        pattern's emotion with a novelty emotion, weighted by match confidence.
        Convex, so a blend of two in-range coordinates stays in range.
        """
        return PADCoordinate.from_array(
            (1.0 - weight) * self.to_array() + weight * other.to_array()
        )

    def __add__(self, other: "PADCoordinate") -> "PADCoordinate":
        return PADCoordinate.from_array(self.to_array() + other.to_array())

    def __sub__(self, other: "PADCoordinate") -> "PADCoordinate":
        return PADCoordinate.from_array(self.to_array() - other.to_array())

    def __mul__(self, scalar: float) -> "PADCoordinate":
        return PADCoordinate.from_array(self.to_array() * float(scalar))

    __rmul__ = __mul__


def saturate(
    coordinate: PADCoordinate,
    bound: float = None,
    sharpness: float = None,
) -> PADCoordinate:
    """Bend a coordinate asymptotically toward the axis bounds without clamping.

    `y = x / (1 + |x/bound|^n)^(1/n)` per axis: strictly monotonic, smooth
    everywhere, and approaching `bound` only in the limit. A hard clamp is the
    boundary this project forbids — it collapses every coordinate past the limit
    onto the same point, destroying the distinction between "very intense" and
    "more intense still", which is exactly what §13's intensity ceilings need to
    be able to see.

    The asymptote is exact in real arithmetic but not in float64: past roughly
    78x the bound at the default sharpness, the deviation underflows and
    coordinates round to exactly the bound. That is a floating-point limit
    rather than a reintroduced clamp, and the crossover is a documented function
    of `PAD_SATURATION_SHARPNESS` (see config) rather than a surprise — but it
    does mean the never-reaches guarantee is a guarantee about the range the
    system actually operates in, not about all representable inputs.

    **Apply once, at the point a coordinate is produced.** The map is not
    idempotent: saturating an already-saturated coordinate compresses it again.
    Only EAL's novelty blend can currently produce an out-of-range coordinate
    (convex blending cannot), so that is where this belongs — not in
    `PADCoordinate.__init__`, which would compress every coordinate in the
    system on every construction and compound on itself.
    """
    if bound is None:
        bound = config.PAD_AXIS_MAX
    if sharpness is None:
        sharpness = config.PAD_SATURATION_SHARPNESS
    if bound <= 0.0:
        raise ValueError(f"bound must be positive, got {bound}")
    if sharpness <= 0.0:
        raise ValueError(f"sharpness must be positive, got {sharpness}")

    values = coordinate.to_array()
    scaled = np.abs(values / bound) ** sharpness
    return PADCoordinate.from_array(values / (1.0 + scaled) ** (1.0 / sharpness))


def validate_axis_bounds() -> None:
    """Reject an asymmetric PAD range, at import rather than in the hot path.

    `saturate` is symmetric in a single `bound`, so it can only express a
    symmetric range — `PAD_AXIS_MIN` was declared and read by nothing, which
    made it harmless while the range stayed symmetric and a silent failure the
    moment it did not. An edit to the lower bound would have changed the
    documented coordinate space and nothing else. Kept rather than deleted,
    because the negative bound is part of §8's stated space and every prompt
    asserts it.

    **Checked once, at module import, deliberately.** Configuration is fixed for
    the life of a process, so a per-call check re-answers a question that cannot
    change while adding a way for a live instance to die mid-turn on a value it
    started up with quite happily. A guard that can fire during a run on
    legitimate config is a trap rather than a guard; this one fires before an
    instance exists.
    """
    if config.PAD_AXIS_MIN != -config.PAD_AXIS_MAX:
        raise ValueError(
            f"PAD bounds are asymmetric ({config.PAD_AXIS_MIN}, "
            f"{config.PAD_AXIS_MAX}) but the saturating map is symmetric in a "
            f"single bound — the map would silently ignore the lower one"
        )


validate_axis_bounds()


NEUTRAL = PADCoordinate(0.0, 0.0, 0.0)
"""The origin of PAD space.

Not a personality claim and not a resting state the AI is steered toward — it
is the reference point `intensity()` measures from. §15's actual starting
coordinate is a jittered seed, applied at genesis, not this.
"""


def weighted_mean(
    coordinates: Iterable[PADCoordinate], weights: Iterable[float]
) -> PADCoordinate:
    """Weighted centroid of PAD coordinates.

    Returns NEUTRAL for an empty input or zero total weight — the continuous
    limit of the calculation as weight mass vanishes, not a special case
    branched around. A genuinely empty store has no centroid to report and the
    origin is the only non-arbitrary answer.
    """
    coordinate_list = list(coordinates)
    weight_array = np.asarray(list(weights), dtype=float)

    if not coordinate_list:
        return NEUTRAL
    if weight_array.shape != (len(coordinate_list),):
        raise ValueError(
            f"got {len(coordinate_list)} coordinates but {weight_array.size} weights"
        )
    if np.any(weight_array < 0.0):
        raise ValueError("weights must be non-negative")

    total = float(weight_array.sum())
    if total == 0.0:
        return NEUTRAL

    stacked = np.stack([c.to_array() for c in coordinate_list])
    return PADCoordinate.from_array(weight_array @ stacked / total)
