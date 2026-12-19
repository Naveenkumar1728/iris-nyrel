"""D3: a memory carries TWO separately measured values, never combined. No model.

* the weight — how much the moment changed her (the QC delta at storage, R8);
* the measured self-reference — how much its words resembled her own-side memories (R6),
  or None when there was nothing to measure against.

Neither enters the other's stored value and no constant mixes them: the pull that used to add
the self-reference grade into the weight is gone, and these tests would fail if it came back.
"""

import json

import numpy as np
import pytest

from nyrel.eal.encoding import ESVCEncoder, HashingContentEncoder
from nyrel.emotion.pad import PADCoordinate
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import StubReasoner
from nyrel.substrate import persistence
from nyrel.substrate.items import MemoryItem, Origin
from nyrel.substrate.store import Substrate

PAD = PADCoordinate(0.21, -0.13, 0.07)


def instance(seed=9):
    return Orchestrator(reasoner=StubReasoner(settling=0.6), rng=np.random.default_rng(seed))


def item(weight, self_reference, amplitude=0.31,
         reaction=PADCoordinate(0.22, -0.35, 0.18)):
    return MemoryItem(content="a synthetic fixture sentence", pad=PAD,
                      self_referentiality=weight, self_reference=self_reference, reaction=reaction,
                      content_vector=(), amplitude=amplitude, origin=Origin.LEAD,
                      sequence=0, timestamp=1.0)


# ── stored separately ───────────────────────────────────────────────────────

def test_the_first_item_has_a_weight_and_no_evidence_of_self_reference():
    orchestrator = instance()
    orchestrator.take_turn("the gate was left open", 0.33)
    lead = orchestrator.substrate.items[0]
    assert lead.self_reference is None                 # nothing to measure against: absent
    assert 0.0 < lead.self_referentiality <= 1.0       # but the moment still has a weight


def test_once_memory_exists_both_values_are_stored_and_they_differ():
    orchestrator = instance()
    orchestrator.run_genesis(max_iterations=12)
    orchestrator.take_turn("the gate was left open", 0.33)
    lead, hers = orchestrator.substrate.items[-2:]
    for stored in (lead, hers):
        assert stored.self_reference is not None and 0.0 <= stored.self_reference <= 1.0
        assert stored.self_reference != stored.self_referentiality


def test_the_stored_self_reference_does_not_enter_the_weight():
    """No pull, no mixing constant: write the same moment with the stored value swept across
    its whole range and the weight is identical to the last bit."""
    weights, stored = [], []
    for grade in (0.03, 0.27, 0.58, 0.96):
        orchestrator = instance()
        orchestrator.run_genesis(max_iterations=12)
        real_write = orchestrator._write

        def write(content, pad, origin, amplitude, opening, self_reference, reaction,
                  grade=grade):
            return real_write(content, pad, origin, amplitude, opening, grade, reaction)

        orchestrator._write = write
        orchestrator.take_turn("the gate was left open", 0.33)
        lead = orchestrator.substrate.items[-2]
        weights.append(lead.self_referentiality)
        stored.append(lead.self_reference)
    assert stored == [0.03, 0.27, 0.58, 0.96]
    assert weights == [weights[0]] * 4


def test_the_weight_function_takes_the_delta_and_the_baseline_and_nothing_else():
    import inspect

    from nyrel import config
    from nyrel.substrate.weighting import self_referentiality_weight

    assert list(inspect.signature(self_referentiality_weight).parameters) == [
        "delta_magnitude", "resting_baseline"]
    for removed in ("SELF_REF_PRIOR_QC_PULL", "SELF_REF_PRIOR_BY_ORIGIN", "SELF_REF_LOGIT_EPSILON"):
        assert not hasattr(config, removed)


def test_the_two_values_are_separate_but_not_unrelated():
    """CHARACTERISATION, for the lead. Measured self-reference still reaches the weight by one
    honest route: a sentence that is more about her moves her self-side emotion further (§6
    step 3), and that movement is part of the change the weight measures. Nothing adds the one
    to the other; the weight simply reports a bigger change. Small: 0.713 to 0.719 across the
    whole range here."""
    weights = []
    for grade in (0.03, 0.27, 0.58, 0.96):
        orchestrator = instance()
        orchestrator.run_genesis(max_iterations=12)
        orchestrator._self_reference = lambda text, grade=grade: grade
        orchestrator.take_turn("the gate was left open", 0.33)
        weights.append(orchestrator.substrate.items[-2].self_referentiality)
    assert weights == sorted(weights) and weights[0] < weights[-1]
    assert weights[-1] - weights[0] < 0.02


def test_a_thought_stores_its_own_measured_self_reference():
    orchestrator = instance()
    orchestrator.run_genesis(max_iterations=12)
    thoughts = [i for i in orchestrator.substrate.items if i.origin is Origin.EAL_MONOLOGUE]
    assert thoughts[0].self_reference is None
    assert all(t.self_reference is not None for t in thoughts[1:])


# ── which value goes where ──────────────────────────────────────────────────

def test_the_match_signature_carries_self_reference_not_weight():
    encoder = ESVCEncoder(HashingContentEncoder(64))
    base = encoder.encode_item(item(0.20, 0.45), update=False)
    other_weight = encoder.encode_item(item(0.90, 0.45), update=False)
    other_reference = encoder.encode_item(item(0.20, 0.85), update=False)
    assert np.array_equal(base, other_weight, equal_nan=True)       # weight is not in it
    assert not np.array_equal(base, other_reference, equal_nan=True)


def test_no_evidence_is_absent_from_the_signature_not_zero():
    encoder = ESVCEncoder(HashingContentEncoder(64))
    absent = encoder.encode_item(item(0.20, None), update=False)
    zero = encoder.encode_item(item(0.20, 0.0), update=False)
    # The self-reference slot is the last of the five situational components, which sit
    # before the three-component reaction block.
    assert np.isnan(absent[-4]) and zero[-4] == 0.0


def test_the_wall_reads_the_weight():
    substrate = Substrate()
    substrate.write("x", PAD, 0.8, Origin.EAL_MONOLOGUE, None, self_reference=0.1, reaction=PADCoordinate(-0.47, 0.36, -0.08))
    substrate.write("y", PAD, 0.2, Origin.LEAD, 0.3, self_reference=0.9, reaction=PADCoordinate(0.12, 0.58, -0.33))
    self_view = [w for _, w in substrate.weighted_view(1.0)]
    assert self_view == pytest.approx([0.8, 0.2])


# ── validation and persistence ──────────────────────────────────────────────

@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan")])
def test_a_self_reference_outside_its_range_is_refused(bad):
    with pytest.raises(ValueError, match="self_reference"):
        item(0.5, bad)


def test_both_values_survive_a_round_trip_and_absence_stays_absence(tmp_path):
    identity = HashingContentEncoder().identity
    substrate = Substrate()
    substrate.write("x", PAD, 0.8, Origin.EAL_MONOLOGUE, None, self_reference=None, reaction=None)
    substrate.write("y", PAD, 0.2, Origin.LEAD, 0.3, self_reference=0.64, reaction=PADCoordinate(-0.26, -0.41, 0.52))
    path = tmp_path / "substrate.json"
    persistence.save(substrate, path, encoder_identity=identity)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert [r["self_reference"] for r in payload["items"]] == [None, 0.64]
    assert [r["self_referentiality"] for r in payload["items"]] == [0.8, 0.2]
    loaded = persistence.load(path, encoder_identity=identity)
    assert loaded.items == substrate.items


def test_a_store_from_before_the_revision_is_refused(tmp_path):
    identity = HashingContentEncoder().identity
    payload = persistence.to_dict(Substrate(), identity)
    payload["format_version"] = 4
    with pytest.raises(ValueError, match="format version"):
        persistence.from_dict(payload, identity)
