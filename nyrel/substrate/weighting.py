"""An item's weight, and a sentence's measured self-reference (§7; rulings R8 and R6).

**R8 — weight is how much that moment changed her.** The turn's QC delta accumulated up to the
write, normalised against the rolling resting baseline the QC layer already maintains for
§10's convergence check, through a saturating map onto [0, 1): `r / (1 + r)`. That is the
whole weight. The hand-set origin priors (P-Cortex -1.0, conversational -0.5, monologue +1.0)
and the QC self-reference pull (+1.0 × grade) were CALIBRATE placeholders and are removed.
With them gone the log-odds construction did nothing — `sigmoid(logit(e)) = e` — so it is
removed too.

What remains of provenance: `Origin` still records who wrote an item, because R3 needs it to
put each item in its structural role. It no longer touches the weight.

**Consequence worth stating.** The weight also places an item on §7's wall between the general
view (#2) and the self view (#3). With priors gone, that position now means only "how much this
moved her": a moment that changed her a great deal sits toward the self side and is weighted
down in #2's view, whoever said it.

**Write ordering, unchanged.** The delta is the one accumulated so far this turn, from the
turn's opening snapshot to the projected state including this write's own content — causally
prior to the write and defined for the first write of a turn.

**Cold start, unchanged.** With no resting history the baseline is 0, the ratio is very large,
and the weight tends to 1, with no branch.

**R6 — self-reference is measured, and absence is represented.** How much a sentence is about
her is read off her memory: the similarity-weighted mean of the weights of the memories it
resembles. With no memory to resemble there is no evidence, and that is `None` — not 0.0,
which would be a claim (a sentence entirely about the world) the empty store cannot make.
Consumers treat `None` as absence: a masked component, no update, no term.

This module deliberately does not import from `nyrel.qc`: it takes the delta and baseline as
plain numbers, keeping the layer dependency one-directional.
"""

from __future__ import annotations

import math
from typing import Sequence

from nyrel import config
from nyrel.substrate.items import MemoryItem


def self_referentiality_weight(delta_magnitude: float, resting_baseline: float) -> float:
    """How much the moment changed her, in [0, 1): `r / (1 + r)`, r = delta / baseline."""
    if delta_magnitude < 0.0:
        raise ValueError(f"delta_magnitude must be non-negative, got {delta_magnitude}")
    if resting_baseline < 0.0:
        raise ValueError(f"resting_baseline must be non-negative, got {resting_baseline}")
    ratio = delta_magnitude / (resting_baseline + config.SELF_REF_BASELINE_EPSILON)
    return ratio / (1.0 + ratio)


def sparse_cosine_distance(a: Sequence[tuple[int, float]], b: Sequence[tuple[int, float]]) -> float:
    """Cosine distance between two sparse (index, value) content vectors."""
    left = dict(a)
    dot = sum(value * left.get(index, 0.0) for index, value in b)
    norm_a = math.sqrt(sum(value * value for value in left.values()))
    norm_b = math.sqrt(sum(value * value for _, value in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0      # no direction, so similar to nothing — as `eal.clustering.cosine_distance`
    return 1.0 - dot / (norm_a * norm_b)


def measured_self_reference(
    content_vector: Sequence[tuple[int, float]],
    memories: Sequence[MemoryItem],
    scale: float = config.EAL_DBSCAN_EPS,
) -> float | None:
    """How much a sentence is about her, measured against her memory — or None.

    `Σ kᵢ·wᵢ / Σ kᵢ` over memories with content, where `kᵢ = exp(-dᵢ / scale)` is the
    sentence's meaning-similarity to memory i (cosine distance in the content encoder's
    space) and `wᵢ` is that memory's weight — its position on the wall toward her own side.
    So the reading is high near memories that sit on her side and low near general ones:
    "self-related versus general", as a single continuous quantity.

    `scale` is the same falloff EAL matching uses (`exp(-d / eps)`), so "similar" means one
    thing throughout. Its value, `EAL_DBSCAN_EPS`, is one of the underived constants and is
    flagged as such in the revision assessment.

    Returns None — no evidence — when the sentence has no content, or no memory has content
    to resemble. Not 0.0.
    """
    if not content_vector:
        return None
    total = weighted = 0.0
    for memory in memories:
        if not memory.content_vector:
            continue
        k = math.exp(-sparse_cosine_distance(content_vector, memory.content_vector) / scale)
        total += k
        weighted += k * memory.self_referentiality
    if total == 0.0:
        return None
    return weighted / total
