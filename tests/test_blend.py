"""R5: similar memories blend, weighted by similarity — a gradient, not the top-1 cluster.

Before the revision `decide` took the single nearest cluster's emotion. Now every stored memory
contributes its emotion in proportion to its similarity to the situation (the `exp(-d/eps)`
falloff EAL already used for proximity) times this instance's view weight, so a situation
between two remembered ones gets an emotion between theirs. The encoder is unchanged: R5's
switch to matching by meaning is STOPPED (Phase 1.1 found no candidate above chance at telling
paraphrases from opposites), so these tests use plain vectors and are encoder-independent.
"""

import math

import numpy as np
import pytest

from nyrel.eal.clustering import ClusterSpace
from nyrel.eal.instance import EALInstance
from nyrel.eal.matching import blend
from nyrel.emotion.pad import NEUTRAL, PADCoordinate
from nyrel.substrate.items import Origin
from nyrel.substrate.store import Substrate

WARM = PADCoordinate(0.7, 0.1, 0.2)
COLD = PADCoordinate(-0.6, 0.3, -0.1)


def unit(*values):
    v = np.array(values, dtype=float)
    return v / np.linalg.norm(v)


def two_memories(eps=0.5, min_samples=99):
    """Two remembered situations with opposite emotions — and no cluster at all, because
    min_samples is out of reach: the blend must not need clusters."""
    space = ClusterSpace(eps=eps, min_samples=min_samples)
    space.add(unit(1.0, 0.0), WARM, item_id=10, sample_weight=0.83)
    space.add(unit(0.0, 1.0), COLD, item_id=11, sample_weight=0.77)
    assert not space.clusters
    return space


def test_a_situation_between_two_memories_gets_an_emotion_between_them():
    found = blend(two_memories(), unit(1.0, 1.0))
    assert COLD.pleasure < found.emotion.pleasure < WARM.pleasure


def test_the_emotion_moves_continuously_with_the_situation():
    space = two_memories()
    pleasures = [blend(space, unit(math.cos(a), math.sin(a))).emotion.pleasure
                 for a in np.linspace(0.0, math.pi / 2, 9)]
    assert pleasures == sorted(pleasures, reverse=True)          # warm fading into cold
    steps = np.diff(pleasures)
    assert np.max(np.abs(steps)) < 0.5 * (WARM.pleasure - COLD.pleasure), "it snapped"


def test_weights_are_similarity_times_view_weight():
    space = two_memories(eps=0.5)
    query = unit(1.0, 0.4)
    k_warm = math.exp(-(1 - query @ unit(1.0, 0.0)) / 0.5) * 0.83
    k_cold = math.exp(-(1 - query @ unit(0.0, 1.0)) / 0.5) * 0.77
    found = blend(space, query)
    shares = dict(found.contributions)
    assert shares[10] == pytest.approx(k_warm / (k_warm + k_cold))
    assert shares[11] == pytest.approx(k_cold / (k_warm + k_cold))


def test_credit_spreads_over_every_memory_and_sums_to_one():
    found = blend(two_memories(), unit(1.0, 0.2))
    assert {item_id for item_id, _ in found.contributions} == {10, 11}
    assert sum(share for _, share in found.contributions) == pytest.approx(1.0)


def test_confidence_is_the_familiarity_of_the_most_similar_memory():
    space = two_memories(eps=0.5)
    exact = blend(space, unit(1.0, 0.0))
    between = blend(space, unit(1.0, 1.0))
    assert exact.confidence == pytest.approx(1.0)
    assert between.confidence == pytest.approx(math.exp(-(1 - unit(1.0, 1.0) @ unit(1.0, 0.0)) / 0.5))


def test_with_nothing_stored_there_is_no_memory_emotion_and_no_confidence():
    found = blend(ClusterSpace(), unit(1.0, 0.0))
    assert found.emotion is None and found.confidence == 0.0 and found.contributions == ()


def test_standing_scales_a_memorys_radius():
    """§8's trust radius survives, per memory: poor standing narrows what reaches it."""
    space = two_memories()
    query = unit(1.0, 1.0)
    neutral = dict(blend(space, query, balances={}, balance_scale=1.0).contributions)[10]
    discredited = dict(blend(space, query, balances={10: -3.0}, balance_scale=1.0).contributions)[10]
    assert discredited < neutral


def test_characterisation_many_unrelated_memories_pull_the_blend_toward_their_mean():
    """CHARACTERISATION of a risk flagged for the lead, pinned rather than left as prose: a fixed
    falloff gives every memory SOME weight, so enough dissimilar memories outweigh one exact
    match. With 60 unrelated cold memories, an exact repeat of the one warm memory still blends
    toward cold. The ruling specifies similarity weighting; this shows its cost at scale."""
    space = ClusterSpace(eps=0.5, min_samples=999)
    space.add(unit(1.0, 0.0, 0.0), WARM, item_id=0, sample_weight=0.8)
    rng = np.random.default_rng(29)
    for i in range(60):
        space.add(unit(0.0, *rng.random(2)), COLD, item_id=1 + i, sample_weight=0.8)
    found = blend(space, unit(1.0, 0.0, 0.0))
    assert found.confidence == pytest.approx(1.0)                  # it IS familiar...
    assert found.emotion.pleasure < 0.0                            # ...yet the blend is cold


def test_decide_uses_the_blend_and_accepts_absent_self_reference():
    instance = EALInstance(view_position=0.0, eps=0.5, min_samples=99)
    substrate = Substrate()
    substrate.write("the kettle clicked off", WARM, 0.21, Origin.LEAD, 0.06, self_reference=0.44, reaction=PADCoordinate(0.31, -0.22, 0.14))
    substrate.write("the power went out", COLD, 0.34, Origin.LEAD, 0.05, self_reference=None, reaction=None)
    instance.ingest(substrate)
    applied = instance.decide("the kettle clicked off", NEUTRAL, 0.06, None,
        reaction=None, variation=None)
    assert applied.pad.pleasure > 0.0
    assert {i for i, _ in applied.contributions} == {0, 1}
