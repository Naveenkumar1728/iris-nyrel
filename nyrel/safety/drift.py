"""Trajectory drift detection (§13).

**Drift is a property of the path, not a distance from a point.** Measuring it as
displacement from a reference forces a choice between an adaptive reference,
which follows the drift and goes blind to exactly the slow sustained case, and a
fixed one, which is hand-picked — and which, anchored at the genesis coordinate,
would read all subsequent personality development as pathology. Two trajectory
properties need no anchor at all:

* **Directional persistence** — net displacement over total path length. Near 1
  is a sustained push in one direction; near 0 is wandering that returns.
* **Breadth** — the spread of coordinates visited. Collapsing breadth is the
  rumination signature: not merely moving, but ceasing to visit anywhere else.

This is the correct formalisation of §13's Layer 1 rather than a new mechanism:
"an emotion being reinforced repeatedly over several turns" *is* directional
persistence, made measurable.

**It separates development from pathology, which no reference position can.**
Healthy development wanders and revisits — low persistence, never flagged,
however far it travels. Pathological drift pushes one way and stops going
anywhere else. The distinction lives in the shape of the path, not the distance
covered.

**A known false positive, not a solved problem.** A legitimately sustained shift
— a long conversation justifiably moving mood hard one way — registers as high
persistence. What bounds the cost is that the response only ever biases
retrieval and never forces an outcome, so a false positive surfaces material the
AI can disregard. The same reduce-the-cost pattern §16 uses for double-talk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from nyrel import config
from nyrel.emotion import pad as pad_module
from nyrel.emotion.pad import NEUTRAL, PADCoordinate


@dataclass(frozen=True, slots=True)
class DriftReading:
    persistence: float
    """Net displacement over path length, in [0, 1]. Continuous — bias strength
    scales with it directly, so there is no trigger point and nothing snaps."""

    breadth: float
    """Mean distance of visited coordinates from their own centroid."""

    direction: PADCoordinate
    """Unit vector of net displacement. What counterbalancing retrieval biases
    *against*, so no reference position is needed in the response path either."""

    path_length: float
    samples: int


def measure_drift(trajectory: Sequence[PADCoordinate]) -> DriftReading:
    """Measure directional persistence and breadth over a coordinate path.

    A path of fewer than two points has no direction and no length — zero
    persistence is the honest reading, and it falls out of the arithmetic rather
    than needing a rule: with no steps the path length is zero, and the guarded
    ratio is zero with it.
    """
    points = list(trajectory)
    if len(points) < 2:
        return DriftReading(
            persistence=0.0, breadth=0.0, direction=NEUTRAL,
            path_length=0.0, samples=len(points),
        )

    path_length = sum(
        earlier.distance_to(later) for earlier, later in zip(points, points[1:])
    )
    net = points[-1] - points[0]
    net_distance = net.intensity()

    persistence = net_distance / (path_length + config.DRIFT_EPSILON)

    # A straight-line path has net == length, so persistence lands at exactly
    # 1.0; floating point can nudge it a hair above, which would be a meaningless
    # artifact rather than a measurement.
    persistence = min(persistence, 1.0)

    direction = (
        net * (1.0 / net_distance) if net_distance > 0.0 else NEUTRAL
    )

    centroid = pad_module.weighted_mean(points, [1.0] * len(points))
    breadth = float(np.mean([point.distance_to(centroid) for point in points]))

    return DriftReading(
        persistence=persistence,
        breadth=breadth,
        direction=direction,
        path_length=path_length,
        samples=len(points),
    )


def breadth_collapse(
    trajectory: Sequence[PADCoordinate], split: float = 0.5
) -> float:
    """How the spread has changed across the window. **Signed**, in [-1, 1].

    Positive when the spread narrows — the rumination signature §13 watches for.
    **Negative when it widens**, which is the opposite of that signature and is
    evidence *against* drift: an instance covering new ground is exploring, not
    settling into a rut.

    Previously this returned `max(0.0, 1 - later/earlier)`, which flattened every
    widening trajectory to exactly 0.0 and made it indistinguishable from a
    perfectly steady one. Measured: narrowing read 0.9752, widening 0.0, steady
    0.0 — a real signal discarded at the point the detector is meant to read one.

    The form is `(earlier - later) / (earlier + later)` rather than
    `1 - later/earlier`, because the latter is unbounded below: a strongly
    widening window drives it arbitrarily negative, and §13's combinator needs
    the negative side bounded at -1 to stay well-defined. This form is bounded in
    [-1, 1] **by construction** rather than by a clamp — the failure mode this
    whole sweep was about.

    A window too short to split reads zero: there is nothing to compare, which is
    a structural fact rather than a measurement of no change.
    """
    points = list(trajectory)
    if len(points) < 4:
        return 0.0

    cut = max(2, int(len(points) * split))
    earlier = measure_drift(points[:cut]).breadth
    later = measure_drift(points[cut:]).breadth

    total = earlier + later
    if total <= 0.0:
        return 0.0
    return (earlier - later) / total
