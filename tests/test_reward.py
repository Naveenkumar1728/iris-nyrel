import pytest

from nyrel.emotion.pad import NEUTRAL, PADCoordinate
from nyrel.reward.credit import PendingDecision, RewardLedger, prediction_error


def test_prediction_error_is_euclidean_in_pad_space():
    # Same direction, different intensity: cosine would call this a perfect
    # prediction, which is exactly the failure §8's metric rule guards against.
    predicted = PADCoordinate(0.1, 0.1, 0.1)
    actual = PADCoordinate(0.9, 0.9, 0.9)
    assert prediction_error(predicted, actual) > 0.0
    assert prediction_error(predicted, predicted) == 0.0
    assert prediction_error(predicted, actual) == pytest.approx(
        predicted.distance_to(actual)
    )


def test_a_fresh_ledger_credits_nothing():
    ledger = RewardLedger()
    assert len(ledger) == 0
    assert ledger.total_for(7) == 0.0


def test_reward_distributes_by_contribution_share():
    ledger = RewardLedger()
    ledger.distribute(((1, 0.75), (2, 0.25)), reward=8.0)
    assert ledger.total_for(1) == pytest.approx(6.0)
    assert ledger.total_for(2) == pytest.approx(2.0)


def test_credit_accumulates_across_turns():
    ledger = RewardLedger()
    ledger.distribute(((1, 1.0),), reward=2.0)
    ledger.distribute(((1, 0.5), (2, 0.5)), reward=4.0)
    assert ledger.total_for(1) == pytest.approx(4.0)
    assert ledger.total_for(2) == pytest.approx(2.0)


def test_shares_are_renormalised_so_a_partial_set_cannot_inflate_the_total():
    ledger = RewardLedger()
    ledger.distribute(((1, 0.2), (2, 0.2)), reward=10.0)
    assert ledger.total_for(1) + ledger.total_for(2) == pytest.approx(10.0)


def test_a_split_distributes_credit_across_both_successors():
    # No special case: the members carried the credit, so where they land is
    # where it lands. This is why nothing needs to be keyed to a cluster id.
    ledger = RewardLedger()
    before_split = ((1, 0.25), (2, 0.25), (3, 0.25), (4, 0.25))
    ledger.distribute(before_split, reward=8.0)

    successor_a = ((1, 0.5), (2, 0.5))
    successor_b = ((3, 0.5), (4, 0.5))
    ledger.distribute(successor_a, reward=2.0)
    ledger.distribute(successor_b, reward=2.0)

    assert ledger.total_for(1) == pytest.approx(3.0)
    assert ledger.total_for(3) == pytest.approx(3.0)


def test_empty_contributions_distribute_nothing():
    ledger = RewardLedger()
    ledger.distribute((), reward=5.0)
    assert len(ledger) == 0


def test_pending_decision_is_immutable():
    pending = PendingDecision(predicted=NEUTRAL, contributions=((1, 1.0),))
    with pytest.raises(AttributeError):
        pending.predicted = PADCoordinate(1.0, 0.0, 0.0)


# ── Successor learning ──────────────────────────────────────────────────────

from nyrel.reward.prediction import SuccessorMemory
from nyrel.reward.cycle import SelfRewardCycle
from nyrel.eal.instance import AppliedEmotion
from nyrel.eal.matching import Match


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


def test_cold_start_prediction_is_pure_persistence_as_a_limit():
    # No evidence anywhere, so the learned term is weighted to exactly zero and
    # the arbitrary placeholder coordinate cannot leak into the result.
    memory = SuccessorMemory()
    persistence = PADCoordinate(0.3, -0.2, 0.5)
    prediction = memory.predict(((1, 1.0),), persistence)
    assert prediction.learned_weight == 0.0
    assert prediction.coordinate == persistence


def test_no_contributions_also_predicts_persistence():
    memory = SuccessorMemory()
    persistence = PADCoordinate(0.1, 0.2, 0.3)
    assert memory.predict((), persistence).coordinate == persistence


def test_the_first_observation_moves_an_estimate_all_the_way():
    memory = SuccessorMemory()
    outcome = PADCoordinate(0.8, 0.1, -0.3)
    memory.update(((1, 1.0),), outcome)
    assert memory.successor_for(1).distance_to(outcome) == pytest.approx(0.0)
    assert memory.evidence_for(1) == pytest.approx(1.0)


def test_prediction_shifts_from_persistence_toward_learning_with_evidence():
    memory = SuccessorMemory()
    outcome = PADCoordinate(1.0, 0.0, 0.0)
    persistence = PADCoordinate(0.0, 0.0, 0.0)

    weights = []
    for _ in range(6):
        memory.update(((1, 1.0),), outcome)
        weights.append(memory.predict(((1, 1.0),), persistence).learned_weight)

    assert weights == sorted(weights)          # monotone, never snapping
    assert 0.0 < weights[0] < weights[-1] < 1.0
    assert memory.predict(((1, 1.0),), persistence).coordinate.pleasure > 0.5


def test_successor_evidence_follows_contribution_share():
    memory = SuccessorMemory()
    memory.update(((1, 0.9), (2, 0.1)), PADCoordinate(1.0, 0.0, 0.0))
    assert memory.evidence_for(1) > memory.evidence_for(2)


# ── The signed cycle ────────────────────────────────────────────────────────

def test_nothing_pending_settles_to_none():
    assert SelfRewardCycle().settle(NEUTRAL) is None


def test_the_first_settlement_signals_exactly_zero():
    # With no history nothing is better or worse than typical — the limit, not
    # a special case.
    cycle = SelfRewardCycle()
    cycle.record_decision(applied(NEUTRAL, ((1, 1.0),)))
    result = cycle.settle(PADCoordinate(0.4, 0.0, 0.0))
    assert result.signal == pytest.approx(0.0)


def test_the_update_signal_is_signed_so_standing_can_fall():
    # The defect this fixes: exp(-error/scale) is strictly positive, so feeding
    # it to the ledger directly meant every turn reinforced and a poorly
    # performing pattern could never be unlearned.
    cycle = SelfRewardCycle()
    contributions = ((1, 1.0),)

    # Establish a norm of accurate predictions.
    for _ in range(12):
        cycle.record_decision(applied(NEUTRAL, contributions))
        cycle.settle(NEUTRAL)
    after_good = cycle.ledger.total_for(1)

    # Now predict badly, repeatedly.
    for _ in range(6):
        cycle.record_decision(applied(NEUTRAL, contributions))
        cycle.settle(PADCoordinate(0.9, 0.9, 0.9))
    assert cycle.ledger.total_for(1) < after_good      # standing actually fell


def test_a_better_than_typical_turn_scores_positive():
    # Note the shape of this: because the successor is *learned*, a consistent
    # outcome stops being an error at all — the model learns it. So "better than
    # typical" has to mean better than the instance's own recent accuracy, which
    # is what settling exactly on the prediction demonstrates.
    cycle = SelfRewardCycle()
    contributions = ((1, 1.0),)
    outcomes = [PADCoordinate(0.4, 0.0, 0.0), PADCoordinate(-0.4, 0.0, 0.0)]
    for turn in range(12):
        cycle.record_decision(applied(NEUTRAL, contributions))
        cycle.settle(outcomes[turn % 2])               # unpredictable: real error

    cycle.record_decision(applied(NEUTRAL, contributions))
    result = cycle.settle(cycle.pending.predicted)     # exactly as predicted
    assert result.error == pytest.approx(0.0)
    assert result.signal > 0.0


def test_a_learned_successor_makes_a_repeated_outcome_stop_being_an_error():
    # The property that distinguishes a learned expectation from persistence:
    # a consistent successor is learned, so predicting it is not a standing
    # error the way scoring inertia would be.
    cycle = SelfRewardCycle()
    contributions = ((1, 1.0),)
    outcome = PADCoordinate(0.5, 0.0, 0.0)

    errors = []
    for _ in range(10):
        cycle.record_decision(applied(NEUTRAL, contributions))
        errors.append(cycle.settle(outcome).error)

    assert errors[0] > errors[-1]                      # learned it
    assert errors[-1] < 0.1


def test_reason_from_scratch_credits_the_newly_written_item():
    # With nothing stored there is nothing else to credit, so novelty_share is
    # 1.0 and the new item takes the whole turn — the limit, not a special case.
    cycle = SelfRewardCycle()
    wholly_novel = AppliedEmotion(
        pad=NEUTRAL, confidence=0.0, novelty=NEUTRAL, pattern_emotion=NEUTRAL,
        matched=Match(cluster=None, distance=1.0, confidence=0.0),
        reaction=PADCoordinate(0.18, -0.27, 0.09),
        contributions=(), novelty_share=1.0,
    )
    pending = cycle.record_decision(wholly_novel, new_item_id=42)
    assert pending.contributions == ((42, 1.0),)
    cycle.settle(NEUTRAL)
    assert cycle.successors.evidence_for(42) == pytest.approx(1.0)


def test_scoring_is_relative_to_the_instance_own_norm():
    # A consistently noisy instance is not punished for being noisy: what is
    # scored is doing better or worse than its own typical error.
    noisy = SelfRewardCycle()
    for _ in range(20):
        noisy.record_decision(applied(NEUTRAL, ((1, 1.0),)))
        noisy.settle(PADCoordinate(2.0, 0.0, 0.0))
    steady = noisy.settle(NEUTRAL)
    assert steady is None                              # nothing pending

    noisy.record_decision(applied(NEUTRAL, ((1, 1.0),)))
    typical = noisy.settle(PADCoordinate(2.0, 0.0, 0.0))
    assert abs(typical.signal) < 0.2                   # typical scores near zero


# ── Consolidation into the emotional pattern ────────────────────────────────

from nyrel.reward.plasticity import EmotionalConsolidation


def test_zero_credit_leaves_the_coordinate_exactly_where_it_was():
    # A limit, not a guarded case: the numerator vanishes with the denominator.
    consolidation = EmotionalConsolidation(start=PADCoordinate(0.3, -0.1, 0.2))
    before = consolidation.coordinate
    assert consolidation.consolidate([]) == before
    assert consolidation.consolidate([(0.0, PADCoordinate(1.0, 1.0, 1.0))]) == before


def test_positive_credit_pulls_toward_an_item_emotion():
    consolidation = EmotionalConsolidation()
    moved = consolidation.consolidate([(2.0, PADCoordinate(1.0, 0.0, 0.0))])
    assert 0.0 < moved.pleasure < 1.0          # toward, never all the way


def test_negative_credit_pushes_away():
    consolidation = EmotionalConsolidation()
    moved = consolidation.consolidate([(-2.0, PADCoordinate(1.0, 0.0, 0.0))])
    assert moved.pleasure < 0.0


def test_opposing_credit_cannot_blow_up_the_target():
    # Why this is a displacement sum and not a credit-weighted mean: a signed
    # denominator can pass through zero and send the target out of the space.
    consolidation = EmotionalConsolidation(start=PADCoordinate(0.1, 0.0, 0.0))
    moved = consolidation.consolidate(
        [(3.0, PADCoordinate(1.0, 0.0, 0.0)), (-3.0, PADCoordinate(-1.0, 0.0, 0.0))]
    )
    assert all(abs(axis) < 1.0 for axis in moved.to_array())


def test_repeated_zero_credit_consolidation_is_an_exact_no_op():
    # Regression on a measured flattening artifact: saturate() is deliberately
    # non-idempotent, so applying it per-consolidation walked a coordinate from
    # 0.9 to 0.387 over 2000 no-op updates. The bound belongs at readout.
    consolidation = EmotionalConsolidation(start=PADCoordinate(0.9, 0.0, 0.0))
    before = consolidation.coordinate
    for _ in range(2000):
        consolidation.consolidate([])
    assert consolidation.coordinate == before


def test_only_the_bounded_readout_is_publicly_reachable():
    # The standing rule made structural rather than conventional: nothing
    # outside the class can read the accumulator, so the two values cannot be
    # mixed by consumers.
    consolidation = EmotionalConsolidation(initial=50.0, floor=50.0)
    for _ in range(20):
        consolidation.consolidate([(10.0, PADCoordinate(1.0, 0.0, 0.0))])
    assert consolidation.coordinate.pleasure < 1.0
    assert not [
        name
        for name in dir(consolidation)
        if "accumulator" in name.lower() and not name.startswith("_")
    ]


def test_plasticity_decays_monotonically_to_a_nonzero_floor():
    # Decaying so early interactions shape personality disproportionately (§13);
    # floored so the personality never freezes, which path-dependence needs.
    consolidation = EmotionalConsolidation(initial=0.2, floor=0.02,
                                           evidence_scale=10.0)
    assert consolidation.plasticity == pytest.approx(0.2)

    seen = [consolidation.plasticity]
    for _ in range(200):
        consolidation.consolidate([(1.0, PADCoordinate(0.5, 0.0, 0.0))])
        seen.append(consolidation.plasticity)

    assert seen == sorted(seen, reverse=True)      # monotone decreasing
    assert seen[-1] > 0.02                          # never reaches the floor
    assert seen[-1] < 0.05                          # but gets close


def test_early_experience_moves_the_pattern_further_than_late():
    # The structural form of §13's attachment argument.
    def displacement_after(prior_evidence):
        consolidation = EmotionalConsolidation()
        for _ in range(prior_evidence):
            consolidation.consolidate([(1.0, PADCoordinate(0.5, 0.0, 0.0))])
        before = consolidation.coordinate
        after = consolidation.consolidate([(1.0, PADCoordinate(1.0, 0.0, 0.0))])
        return after.distance_to(before)

    assert displacement_after(0) > displacement_after(200)


# ── Credit is blended, not switched (§18.32) ────────────────────────────────

def blended(contributions, novelty_share):
    return AppliedEmotion(
        pad=NEUTRAL, confidence=0.5, novelty=NEUTRAL, pattern_emotion=NEUTRAL,
        matched=Match(cluster=None, distance=1.0, confidence=0.5),
        reaction=PADCoordinate(0.18, -0.27, 0.09),
        contributions=contributions, novelty_share=novelty_share,
    )


def test_credit_splits_between_existing_material_and_the_new_item():
    # The discretisation that slipped through: "no confident match" was treated
    # as binary and credited only the newly written item, which left successor
    # evidence at zero forever because a fresh item is never matched again.
    cycle = SelfRewardCycle()
    pending = cycle.record_decision(
        blended(((1, 0.6), (2, 0.4)), novelty_share=0.25), new_item_id=99
    )
    shares = dict(pending.contributions)
    assert shares[1] == pytest.approx(0.6 * 0.75)
    assert shares[2] == pytest.approx(0.4 * 0.75)
    assert shares[99] == pytest.approx(0.25)
    assert sum(shares.values()) == pytest.approx(1.0)


def test_a_wholly_novel_turn_still_credits_only_the_new_item():
    # The limit at the empty end: nothing stored, so the new item genuinely is
    # the whole of what this turn produced.
    cycle = SelfRewardCycle()
    pending = cycle.record_decision(blended((), novelty_share=1.0), new_item_id=7)
    assert pending.contributions == ((7, 1.0),)


def test_successor_evidence_now_accumulates_on_existing_items():
    # The property that was structurally unreachable before: evidence lands on
    # material that will be matched again, so learned_weight can climb.
    cycle = SelfRewardCycle()
    for turn in range(6):
        cycle.record_decision(
            blended(((1, 1.0),), novelty_share=0.3), new_item_id=100 + turn
        )
        cycle.settle(PADCoordinate(0.4, 0.0, 0.0))
    assert cycle.successors.evidence_for(1) > 0.0

    pending = cycle.record_decision(
        blended(((1, 1.0),), novelty_share=0.3), new_item_id=200
    )
    learned = cycle.successors.predict(pending.contributions, persistence=NEUTRAL)
    assert learned.learned_weight > 0.0


# ── The pending decision does not survive a failed turn ─────────────────────

def test_discarding_a_pending_decision_leaves_nothing_to_settle():
    cycle = SelfRewardCycle()
    cycle.record_decision(blended(((1, 1.0),), novelty_share=0.0))
    assert cycle.pending is not None
    cycle.discard_pending()
    assert cycle.pending is None
    assert cycle.settle(NEUTRAL) is None


# ── §18.54: the pending-decision invariant, made explicit ───────────────────

def test_recording_a_second_decision_without_settling_fails_loudly():
    """Overwriting silently would drop the first decision's settlement, and a
    dropped settlement leaves no trace: no prediction error, no ledger update,
    no successor evidence, and nothing downstream waiting for it. §16's
    Direction B is the path that would do it — one utterance, two decisions."""
    cycle = SelfRewardCycle()
    outstanding = applied(PADCoordinate(0.1, 0.2, 0.3), ((0, 1.0),))
    cycle.record_decision(outstanding, new_item_id=1)

    with pytest.raises(RuntimeError, match="already outstanding"):
        cycle.record_decision(outstanding, new_item_id=2)


def test_settling_or_discarding_clears_the_way_for_the_next_decision():
    outstanding = applied(PADCoordinate(0.1, 0.2, 0.3), ((0, 1.0),))
    for release in (
        lambda cycle: cycle.settle(PADCoordinate(0.1, 0.2, 0.3)),
        lambda cycle: cycle.discard_pending(),
    ):
        cycle = SelfRewardCycle()
        cycle.record_decision(outstanding, new_item_id=1)
        release(cycle)
        assert cycle.pending is None
        cycle.record_decision(outstanding, new_item_id=2)      # no raise
