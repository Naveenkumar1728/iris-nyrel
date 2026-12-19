"""R8: an item's weight is how much that moment changed her. R6: self-reference is measured.

Replaces the pre-revision tests of origin priors, the QC self-reference pull and the pending
proxy. Each removal is asserted rather than left untested, so the absence is a decision on the
record and not an omission.
"""

import inspect
import math

import pytest

from nyrel.emotion.pad import PADCoordinate
from nyrel.substrate.items import MemoryItem, Origin
from nyrel.substrate import weighting
from nyrel.substrate.weighting import measured_self_reference, self_referentiality_weight


# ── R8: weight = evidence ──────────────────────────────────────────────────

def test_cold_start_saturates_high_without_a_branch():
    assert self_referentiality_weight(delta_magnitude=0.01, resting_baseline=0.0) > 0.99


def test_weight_is_exactly_the_evidence_with_nothing_added():
    for delta, baseline in ((0.3, 1.0), (1.0, 1.0), (5.0, 0.5)):
        ratio = delta / (baseline + 1e-6)
        assert self_referentiality_weight(delta, baseline) == pytest.approx(ratio / (1 + ratio))


def test_a_moment_that_changed_nothing_weighs_nothing():
    """No prior lifts it any more: zero change is zero weight."""
    assert self_referentiality_weight(0.0, 1.0) == 0.0


def test_weight_rises_monotonically_with_delta():
    weights = [self_referentiality_weight(d, 1.0) for d in (0.0, 0.5, 1.0, 2.0, 10.0)]
    assert weights == sorted(weights)


def test_weight_falls_as_the_resting_baseline_rises():
    assert self_referentiality_weight(1.0, 0.1) > self_referentiality_weight(1.0, 10.0)


def test_rejects_negative_inputs():
    with pytest.raises(ValueError):
        self_referentiality_weight(-1.0, 1.0)
    with pytest.raises(ValueError):
        self_referentiality_weight(1.0, -1.0)


def test_neither_origin_nor_a_pull_can_reach_the_weight():
    """R8 removed the hand-set origin priors. The QC pull is also absent: R6 would refill it,
    but its coefficient was a CALIBRATE constant of the same kind R8 removes, so that refill
    is STOPPED pending a ruling (revision assessment, R6/R8)."""
    parameters = set(inspect.signature(self_referentiality_weight).parameters)
    assert parameters == {"delta_magnitude", "resting_baseline"}
    assert not hasattr(weighting, "pending_self_referentiality")


# ── R6: measured self-reference ────────────────────────────────────────────

def item(content_vector, weight, sequence):
    return MemoryItem(content="x", pad=PADCoordinate(0.1, -0.2, 0.05), self_referentiality=weight,
                      self_reference=0.52, reaction=PADCoordinate(0.31, -0.22, 0.14), content_vector=content_vector, origin=Origin.EAL_MONOLOGUE, amplitude=None,
                      sequence=sequence, timestamp=1.0 + sequence)


SELFISH = ((0, 1.0),)          # a direction her self-related memories sit in
WORLDLY = ((1, 1.0),)          # an orthogonal one


def test_no_memories_is_no_evidence_not_zero():
    assert measured_self_reference(SELFISH, []) is None


def test_a_sentence_with_no_content_is_no_evidence():
    assert measured_self_reference((), [item(SELFISH, 0.9, 0)]) is None


def test_empty_memories_are_not_evidence_either():
    """An item whose text encoded to nothing has no meaning to resemble."""
    assert measured_self_reference(SELFISH, [item((), 0.7, 0)]) is None


def test_it_reads_high_near_self_related_memories_and_low_near_general_ones():
    memories = [item(SELFISH, 0.9, 0), item(WORLDLY, 0.2, 1)]
    near_self = measured_self_reference(SELFISH, memories)
    near_world = measured_self_reference(WORLDLY, memories)
    assert near_self > near_world


def test_it_is_the_similarity_weighted_mean_of_memory_weights():
    memories = [item(SELFISH, 0.9, 0), item(WORLDLY, 0.2, 1)]
    scale = 0.35
    k_self, k_world = math.exp(0.0 / scale), math.exp(-1.0 / scale)    # distances 0 and 1
    expected = (k_self * 0.9 + k_world * 0.2) / (k_self + k_world)
    assert measured_self_reference(SELFISH, memories, scale=scale) == pytest.approx(expected)


def test_the_measure_stays_inside_what_the_memories_carry():
    """A convex combination: it can never assert more self-reference than any memory has."""
    memories = [item(SELFISH, 0.63, 0), item(WORLDLY, 0.27, 1), item(((0, 0.6), (1, 0.8)), 0.41, 2)]
    for query in (SELFISH, WORLDLY, ((0, 0.3), (1, 0.3))):
        value = measured_self_reference(query, memories)
        assert 0.27 <= value <= 0.63
