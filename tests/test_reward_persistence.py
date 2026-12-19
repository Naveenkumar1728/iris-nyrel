"""Continuity across restarts (§18).

The longitudinal claims — path dependence, personality compounding, the
realization gap shrinking, early interactions weighing more — are all measured
across sessions. These tests are what make continuity a checked property rather
than an assumed one.
"""

import pytest

from nyrel.eal.instance import AppliedEmotion
from nyrel.eal.matching import Match
from nyrel.emotion.pad import NEUTRAL, PADCoordinate
from nyrel.reward import persistence
from nyrel.reward.cycle import SelfRewardCycle
from nyrel.reward.plasticity import EmotionalConsolidation


def applied(pad, contributions=()):
    return AppliedEmotion(
        pad=pad, confidence=0.5, novelty=pad, pattern_emotion=pad,
        matched=Match(cluster=None, distance=1.0, confidence=0.5),
        reaction=PADCoordinate(0.18, -0.27, 0.09),
        contributions=contributions,
        # These fixtures exercise the ledger and successor mechanics given a set
        # of contributors, so the turn's credit goes to them rather than being
        # split with newly written material.
        novelty_share=0.0,
    )


def lived_in(cycle, consolidation, turns=15):
    """Run enough turns that there is genuinely earned state to lose."""
    outcomes = [PADCoordinate(0.4, 0.1, 0.0), PADCoordinate(-0.2, 0.3, 0.1)]
    for turn in range(turns):
        cycle.record_decision(applied(NEUTRAL, ((turn % 4, 1.0),)))
        cycle.settle(outcomes[turn % 2])
        consolidation.consolidate([(0.7, outcomes[turn % 2])])
    return cycle, consolidation


# ── The accumulator hazard ──────────────────────────────────────────────────

def test_save_load_save_is_identity_on_the_accumulator(tmp_path):
    # The specific hazard: persisting the bounded readout and reloading it as
    # the accumulator applies the saturating map an extra time per restart —
    # §11's compounding bug reintroduced through the save path, where it would
    # present as slow personality flattening rather than as an obvious defect.
    _, consolidation = lived_in(SelfRewardCycle(), EmotionalConsolidation())

    first = consolidation.state_dict()
    reloaded = EmotionalConsolidation.from_state(first)
    second = reloaded.state_dict()

    assert second["accumulator"] == pytest.approx(first["accumulator"])
    assert second["evidence"] == pytest.approx(first["evidence"])


def test_the_accumulator_not_the_readout_is_what_round_trips():
    consolidation = EmotionalConsolidation(initial=50.0, floor=50.0)
    for _ in range(30):
        consolidation.consolidate([(10.0, PADCoordinate(1.0, 0.0, 0.0))])

    saved = consolidation.state_dict()["accumulator"]
    readout = consolidation.coordinate.to_array()

    # If these were the same value the map would already have been applied, and
    # the restart would silently apply it again.
    assert saved[0] > readout[0]
    assert saved[0] > 1.0            # the accumulator is genuinely unbounded


def test_many_restarts_cause_no_drift(tmp_path):
    # The failure this guards is cumulative and invisible per-restart: a 4%
    # compression each time looks like nothing once and like flattening after
    # fifty sessions.
    path = tmp_path / "reward_state.json"
    cycle, consolidation = lived_in(SelfRewardCycle(), EmotionalConsolidation())
    persistence.save(cycle, consolidation, path)

    original_coordinate = consolidation.coordinate
    original_accumulator = consolidation.state_dict()["accumulator"]

    for _ in range(50):
        cycle, consolidation = persistence.load(path)
        persistence.save(cycle, consolidation, path)

    assert consolidation.coordinate == original_coordinate
    assert consolidation.state_dict()["accumulator"] == pytest.approx(
        original_accumulator
    )


# ── Everything earned survives ──────────────────────────────────────────────

def test_reward_standing_survives_a_restart(tmp_path):
    path = tmp_path / "reward_state.json"
    cycle, consolidation = lived_in(SelfRewardCycle(), EmotionalConsolidation())
    before = cycle.ledger.totals
    assert before                                   # there is something to lose

    persistence.save(cycle, consolidation, path)
    restored, _ = persistence.load(path)

    assert restored.ledger.totals == pytest.approx(before)
    assert restored.ledger.balance_scale == pytest.approx(cycle.ledger.balance_scale)


def test_successor_estimates_survive_a_restart(tmp_path):
    path = tmp_path / "reward_state.json"
    cycle, consolidation = lived_in(SelfRewardCycle(), EmotionalConsolidation())
    persistence.save(cycle, consolidation, path)
    restored, _ = persistence.load(path)

    for item_id in cycle.ledger.totals:
        assert restored.successors.evidence_for(item_id) == pytest.approx(
            cycle.successors.evidence_for(item_id)
        )
        assert restored.successors.successor_for(item_id).distance_to(
            cycle.successors.successor_for(item_id)
        ) == pytest.approx(0.0)


def test_the_measured_norms_survive_a_restart(tmp_path):
    # The instance's own error norm is what makes reward relative rather than
    # absolute (§11). Losing it would reset what "typical" means.
    path = tmp_path / "reward_state.json"
    cycle, consolidation = lived_in(SelfRewardCycle(), EmotionalConsolidation())
    persistence.save(cycle, consolidation, path)
    restored, _ = persistence.load(path)

    cycle.record_decision(applied(NEUTRAL, ((0, 1.0),)))
    restored.record_decision(applied(NEUTRAL, ((0, 1.0),)))
    outcome = PADCoordinate(0.35, 0.0, 0.0)
    assert restored.settle(outcome).signal == pytest.approx(
        cycle.settle(outcome).signal
    )


def test_plasticity_evidence_survives_so_the_instance_does_not_get_young_again(
    tmp_path,
):
    # §13's attachment argument is structural in the decay of eta. A restart
    # that reset evidence would make every session an early session.
    path = tmp_path / "reward_state.json"
    cycle, consolidation = lived_in(
        SelfRewardCycle(), EmotionalConsolidation(), turns=60
    )
    persistence.save(cycle, consolidation, path)
    _, restored = persistence.load(path)

    assert restored.evidence == pytest.approx(consolidation.evidence)
    assert restored.plasticity == pytest.approx(consolidation.plasticity)
    assert restored.plasticity < EmotionalConsolidation().plasticity


def test_a_pending_decision_survives_so_no_turn_is_orphaned(tmp_path):
    # §11 settles one turn late, so a restart mid-gap must not drop the
    # outstanding prediction.
    path = tmp_path / "reward_state.json"
    cycle, consolidation = lived_in(SelfRewardCycle(), EmotionalConsolidation())
    cycle.record_decision(applied(PADCoordinate(0.2, 0.2, 0.2), ((1, 1.0),)))

    persistence.save(cycle, consolidation, path)
    restored, _ = persistence.load(path)

    assert restored.pending is not None
    assert restored.pending.contributions == cycle.pending.contributions
    assert restored.settle(NEUTRAL) is not None


# ── Boundaries ──────────────────────────────────────────────────────────────

def test_first_boot_starts_fresh_rather_than_failing(tmp_path):
    cycle, consolidation = persistence.load(tmp_path / "absent.json")
    assert len(cycle.ledger) == 0
    assert consolidation.coordinate == NEUTRAL


def test_unknown_format_version_is_rejected(tmp_path):
    payload = persistence.to_dict(SelfRewardCycle(), EmotionalConsolidation())
    payload["format_version"] = 999
    with pytest.raises(ValueError):
        persistence.from_dict(payload)


def test_save_leaves_no_temporary_file_behind(tmp_path):
    path = tmp_path / "reward_state.json"
    persistence.save(SelfRewardCycle(), EmotionalConsolidation(), path)
    assert list(tmp_path.iterdir()) == [path]
