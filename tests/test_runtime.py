"""Sequencing, deterministically (§5, §6). No model anywhere in these tests."""

import ast
import inspect
import textwrap
import time

import numpy as np
import pytest

from nyrel.emotion.pad import NEUTRAL, PADCoordinate
from nyrel.llm.emission import EmissionError
from nyrel.qc.log import StateTag
from nyrel.reward import persistence
from nyrel.reward.plasticity import EmotionalConsolidation
from nyrel.runtime.machine import Event, State, StateMachine
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import StubReasoner
from nyrel.runtime.seed import AmplitudeReflex, jittered_start


def instance(settling=0.6, seed=1):
    return Orchestrator(
        reasoner=StubReasoner(settling=settling), rng=np.random.default_rng(seed)
    )


# ── State machine ───────────────────────────────────────────────────────────

def test_every_transition_in_the_design_is_legal_and_others_are_not():
    machine = StateMachine()
    assert machine.state is State.GENESIS
    assert machine.fire(Event.GENESIS_CONVERGED) is State.IDLE
    assert machine.fire(Event.USER_INPUT) is State.ACTIVE
    assert machine.fire(Event.SILENCE_DETECTED) is State.SILENCE_WAITING
    assert machine.fire(Event.ESCALATION_CONVERGED) is State.IDLE

    with pytest.raises(ValueError):
        machine.fire(Event.SILENCE_DETECTED)     # not a transition from IDLE


def test_genesis_is_never_re_entered():
    machine = StateMachine()
    machine.fire(Event.USER_INPUT)               # interrupted before converging
    assert machine.genesis_is_over
    assert not machine.can(Event.GENESIS_CONVERGED)
    for _ in range(5):
        machine.fire(Event.SILENCE_DETECTED)
        machine.fire(Event.USER_INPUT)
    assert machine.state is not State.GENESIS


# ── Seed (§15) ──────────────────────────────────────────────────────────────

def test_two_fresh_instances_start_at_different_coordinates():
    # Individuality diverges from t=0, before any conversation happens.
    first = jittered_start(np.random.default_rng(1))
    second = jittered_start(np.random.default_rng(2))
    assert first != second
    assert first.distance_to(NEUTRAL) < 0.5      # near neutral, not arbitrary


def test_the_amplitude_reflex_is_relative_and_saturating():
    reflex = AmplitudeReflex(gain=0.3)
    for _ in range(30):
        reflex.arousal_increment(0.2)            # establish what is typical here
    assert reflex.arousal_increment(0.2, update=False) == pytest.approx(0.0, abs=1e-6)
    loud = reflex.arousal_increment(2.0, update=False)
    louder = reflex.arousal_increment(20.0, update=False)
    assert 0.0 < loud < louder < 0.3             # a spike, bounded by the gain


def test_the_seed_authors_no_pleasure_or_dominance():
    # §15: neither reflex says what the AI should find pleasant or feel in
    # control of. Both act on arousal alone.
    reflex = AmplitudeReflex()
    assert isinstance(reflex.arousal_increment(1.0), float)
    assert not [n for n in dir(reflex) if "pleasure" in n or "dominance" in n]


# ── The RER reflex reaches the stored coordinate, bounded (§15; audit F1) ────

def _reflex_measured_turn(orchestrator, measured_amplitude, seed_arousal):
    """Drive one worst-case reflex turn and return the stored `main_emotion`.

    Worst case, from Part 1(b) of the F1 verification:
      * `AmplitudeReflex` initialises its running scale to the first amplitude
        it sees, so six quiet observations at 0.05 drive the "typical" down and
        the spike on the loud turn approaches SEED_AMPLITUDE_GAIN (0.3) rather
        than the ~0.15 a single later observation alone can reach. Fed straight
        to the reflex, not through turns, so no items accumulate and the
        measured turn's match confidence is a deterministic zero (an empty
        cluster space) rather than something §18.81's near-collisions decide.
      * at zero match confidence `decide` yields
        `saturate(current_emotion.arousal + EAL_NOVELTY_AROUSAL_GAIN)`, so
        seeding the consolidation coordinate near the bound pins the pre-reflex
        arousal at ~0.99 (seed 0.95), or holds it clear of the bound for a
        monotonicity check (seed 0.3).
    """
    for _ in range(6):
        orchestrator._reflex.arousal_increment(0.05)
    orchestrator._consolidation = EmotionalConsolidation(
        start=PADCoordinate(0.0, seed_arousal, 0.0)
    )
    orchestrator.take_turn("a sudden shout", measured_amplitude)
    return orchestrator.substrate.main_emotion


def test_the_amplitude_reflex_cannot_push_the_stored_coordinate_out_of_range():
    # F1: the spike was added to the already-saturated `applied.pad` and stored
    # as `main_emotion` without re-bounding, so a loud input on an already-
    # aroused instance stored arousal well past +1.0. With the fix the spike
    # enters `decide` before its single `saturate`, so the readout stays bounded.
    stored = _reflex_measured_turn(instance(), measured_amplitude=25.0,
                                   seed_arousal=0.95)
    for axis, value in (("pleasure", stored.pleasure),
                        ("arousal", stored.arousal),
                        ("dominance", stored.dominance)):
        assert -1.0 <= value <= 1.0, f"stored {axis} left PAD range: {value}"


def test_a_louder_input_still_raises_stored_arousal():
    # Bounding is not the same as ignoring amplitude. `saturate` is monotone, so
    # a larger pre-saturate bias must still lift the stored arousal. Seeded away
    # from the bound (0.3) so the difference is not compressed to nothing.
    quieter = _reflex_measured_turn(instance(), measured_amplitude=0.05,
                                    seed_arousal=0.3).arousal
    louder = _reflex_measured_turn(instance(), measured_amplitude=25.0,
                                   seed_arousal=0.3).arousal
    assert louder > quieter


# ── Turn sequencing (§6 Phase 1) ────────────────────────────────────────────

def test_a_turn_writes_both_sides_and_logs_one_delta():
    orchestrator = instance()
    before_items, before_log = len(orchestrator.substrate), len(orchestrator.log)
    orchestrator.take_turn("hello there", 0.4)

    assert len(orchestrator.substrate) == before_items + 2      # user and AI
    assert len(orchestrator.log) == before_log + 1
    assert orchestrator.log.entries[-1].tag is StateTag.NORMAL_TURN


def test_the_first_turn_transitions_to_active():
    orchestrator = instance()
    assert orchestrator.state is State.GENESIS
    orchestrator.take_turn("first words", 0.3)
    assert orchestrator.state is State.ACTIVE


def test_reward_settles_one_turn_late():
    orchestrator = instance()
    first = orchestrator.take_turn("one", 0.3)
    second = orchestrator.take_turn("two", 0.3)
    assert first.reward is None          # nothing pending yet on turn one
    assert second.reward is not None     # turn two settles turn one


def test_logged_entries_carry_both_coordinates_for_drift():
    orchestrator = instance()
    orchestrator.take_turn("something", 0.3)
    entry = orchestrator.log.entries[-1]
    assert entry.main_emotion is not None
    assert entry.self_referential_emotion is not None


# ── Silence and idle ────────────────────────────────────────────────────────

def test_silence_escalation_runs_and_tags_its_attempts():
    orchestrator = instance()
    orchestrator.take_turn("hello", 0.3)
    for _ in range(3):
        if orchestrator.escalate_silence():
            break
    assert orchestrator.log.with_tag(StateTag.SILENCE_ATTEMPT)


def test_a_user_response_returns_to_active_from_silence():
    orchestrator = instance()
    orchestrator.take_turn("hello", 0.3)
    orchestrator.escalate_silence()
    assert orchestrator.state is State.SILENCE_WAITING
    orchestrator.take_turn("i am back", 0.3)
    assert orchestrator.state is State.ACTIVE


def test_idle_monologue_writes_to_the_self_referential_side():
    orchestrator = instance()
    orchestrator.take_turn("hello", 0.3)
    for _ in range(40):
        if orchestrator.escalate_silence():
            break
    assert orchestrator.state is State.IDLE

    before = orchestrator.substrate.self_referential_emotion
    orchestrator.idle_tick()
    assert orchestrator.substrate.self_referential_emotion != before
    assert orchestrator.log.entries[-1].tag is StateTag.IDLE_MONOLOGUE


def test_idle_monologue_only_runs_in_idle():
    orchestrator = instance()
    orchestrator.take_turn("hello", 0.3)
    with pytest.raises(ValueError):
        orchestrator.idle_tick()


# ── Cross-session continuity ────────────────────────────────────────────────

def test_a_conversation_resumes_across_a_restart(tmp_path):
    # The point of persisting earned state: an instance picks up where it left
    # off rather than starting over.
    path = tmp_path / "reward_state.json"
    orchestrator = instance()
    for turn in range(6):
        orchestrator.take_turn(f"turn number {turn}", 0.3)
    persistence.save(orchestrator.cycle, orchestrator.consolidation, path)

    standing = orchestrator.cycle.ledger.totals
    plasticity = orchestrator.consolidation.plasticity
    coordinate = orchestrator.consolidation.coordinate

    cycle, consolidation = persistence.load(path)
    assert cycle.ledger.totals == pytest.approx(standing)
    assert consolidation.plasticity == pytest.approx(plasticity)
    assert consolidation.coordinate == coordinate
    # A resumed instance is older than a fresh one, which is what §13's
    # attachment argument requires to survive a restart.
    assert consolidation.plasticity < instance().consolidation.plasticity


# ── Genesis convergence (§6, §10, §18.26) ───────────────────────────────────

@pytest.mark.xfail(
    strict=True,
    reason=("EXPECTED FAILURE, documented (lead's ruling D-TEST, 2026-10-19). It asserts that replaying the "
            "old single-pass check_convergence on NORMALISED magnitudes cannot tell settling 0.3 from 0.8. "
            "Since Q1 (the stub's read reactions) and B3 (the newness term) the normalised series does "
            "discriminate (pass 4 against 6), and production no longer uses check_convergence (it uses "
            "settled). strict=True: if it ever passes, the suite fails, so the change is seen."),
)
def test_raw_convergence_discriminates_where_normalised_does_not():
    """Regression on §18.26, asserting the property that is actually true.

    This test previously carried the claim that "comparing normalised
    magnitudes could never fire". That was measured against the colliding stub
    (§18.40) and is false — normalised fires at iteration 9. What it cannot do
    is *discriminate*: the normalising scale comes from the same delta stream,
    so the settling trend is divided out of the numerator before the ratio
    exists, and every reasoner looks alike. Raw keeps it.

    Measured: raw gives 3, 3, 9, 9, never across settling 0.3 / 0.5 / 0.6 / 0.8
    / 0.95; normalised gives 9, 9, 9, 9 for the first four.
    """
    orchestrator = instance(settling=0.5)
    outcome = orchestrator.run_genesis(max_iterations=80)
    assert outcome.converged
    assert outcome.iterations < 80
    assert orchestrator.state is State.IDLE

    # The discrimination itself, on the quantity convergence actually reads.
    fast = instance(settling=0.3).run_genesis(max_iterations=80)
    slow = instance(settling=0.8).run_genesis(max_iterations=80)
    assert fast.iterations < slow.iterations

    # And the normalised series does not separate them. Replayed rather than
    # read off the runs above, because those stop at convergence and would give
    # series of different lengths — the comparison has to be over the same
    # number of iterations to mean anything.
    assert (_replay_firing(0.3, use_raw=False)
            == _replay_firing(0.8, use_raw=False))
    assert (_replay_firing(0.3, use_raw=True)
            != _replay_firing(0.8, use_raw=True))


def _replay_firing(settling, *, use_raw, iterations=16):
    """Iteration at which the check would fire, over a full uninterrupted trace.

    Runs genesis without its early exit so both magnitude series cover the same
    span, then replays `check_convergence` over the chosen one.
    """
    from nyrel import config
    from nyrel.qc.convergence import check_convergence
    from nyrel.qc.delta import StateDelta
    from nyrel.qc.log import DeltaLog
    from nyrel.substrate.items import Origin
    from nyrel.substrate.store import STATE_DIMENSIONS

    orchestrator = instance(settling=settling)
    series = []
    for _ in range(iterations):
        # One genesis pass exactly as `run_genesis` makes it (R7: a thought by Micro-AI #3,
        # its emotion decided by #3's own EAL), minus the early exit.
        opening = orchestrator.substrate.snapshot()
        orchestrator._think(
            orchestrator._surface(orchestrator._relevance()), opening, "genesis")
        measured = orchestrator._meter.measure(
            opening, orchestrator.substrate.snapshot())
        orchestrator.log.record(measured, StateTag.GENESIS_ITERATION)
        series.append((measured.raw_magnitude, measured.magnitude,
                       measured.content_moved))

    replayed = DeltaLog()
    for index, (raw, normalised, moved) in enumerate(series, start=1):
        value = raw if use_raw else normalised
        vector = np.full(STATE_DIMENSIONS, value / np.sqrt(STATE_DIMENSIONS))
        replayed.record(
            StateDelta(raw=vector, normalized=vector, magnitude=value),
            StateTag.GENESIS_ITERATION,
        )
        if check_convergence(value, replayed, config.CONVERGENCE_K_GENESIS,
                             content_moved=moved).low:
            return index
    return None


def test_convergence_is_ordered_by_how_fast_the_reasoner_settles():
    # This test previously asserted the opposite, and said so: "every settling
    # rate from 0.3 to 0.8 converges in the same 2 iterations against the stub,
    # because the stub writes distinct text every pass". That reasoning was
    # sound and its premise was false — the stub's text was `reflection {n} on
    # ...`, and the encoder's token pattern then dropped a bare digit (fixed
    # since, §18.72), so every pass
    # after the first encoded to the *identical* content vector. The uniform
    # result was the collision, not the content term dropping as 1/n. §18.40's
    # content-movement guard is what surfaced it.
    #
    # With the stub writing genuinely distinct text, convergence tracks settling
    # again, which is what the earlier version asked to be told about. Asserted
    # as an ordering rather than as exact counts so it tests the property rather
    # than pinning today's numbers: measured 5, 5, 5, 8. The figures here read
    # 3, 3, 9, 9 until this pass and had been stale since the genesis fix
    # (commit 2bdbda8) changed the counts; the assertion is on ordering, so
    # nothing failed and nothing flagged it.
    rates = [instance(settling=s).run_genesis(max_iterations=80).iterations
             for s in (0.3, 0.5, 0.6, 0.8)]
    assert rates == sorted(rates)
    assert rates[0] < rates[-1]              # and it genuinely separates

    # Genuine non-convergence still has to be reachable.
    exhausted = instance(settling=1.0).run_genesis(max_iterations=40)
    assert exhausted.iterations == 40
    assert not exhausted.converged


def test_a_pathological_reasoner_still_fails_to_converge():
    # Genuine non-convergence must stay possible — it is the evidence the
    # mechanism is measured rather than hardcoded, and §6 already handles the
    # outcome cleanly. A reasoner that never settles must never converge.
    orchestrator = instance(settling=1.0)
    outcome = orchestrator.run_genesis(max_iterations=40)
    assert outcome.iterations == 40
    assert not outcome.converged            # and distinguishably so
    assert orchestrator.state is State.GENESIS


def test_genesis_writes_land_at_high_self_referentiality():
    # The original design decision, broken twice under different mechanisms and
    # now asserted rather than inspected: genesis output is §7 element 3's own
    # definition of self-referential memory, and no external referent exists
    # yet, so it must not land near zero.
    orchestrator = instance(settling=0.8)
    orchestrator.run_genesis(max_iterations=20)

    weights = [item.self_referentiality for item in orchestrator.substrate.items]
    assert weights                                   # genesis wrote something
    assert max(weights) > 0.9                        # the first pass is maximal
    assert min(weights) > 0.05                       # none collapsed to ~0
    assert sum(weights) / len(weights) > 0.2


def test_genesis_writes_are_kept_even_without_convergence():
    # §6: nothing from genesis is held back or discarded, including when it is
    # interrupted or never converges at all.
    orchestrator = instance(settling=1.0)
    orchestrator.run_genesis(max_iterations=8)
    assert len(orchestrator.substrate) == 8
    assert len(orchestrator.log.with_tag(StateTag.GENESIS_ITERATION)) == 8


def test_the_coordinate_moves_before_the_write_it_caused():
    # §7 direction 1. Probing a substrate identical to the turn's opening gives
    # an intra-turn delta of exactly zero, and the weight collapses toward 0
    # rather than toward 1 — the same expression, opposite limit, decided by
    # sequencing. Moving the coordinate first guarantees a nonzero delta.
    orchestrator = instance(settling=0.8)
    orchestrator.run_genesis(max_iterations=6)
    first = orchestrator.substrate.items[0]
    assert first.self_referentiality > 0.9


# ── A refused emission ends the pass, not the run (§6, §18.88) ──────────────
#
# The seam refuses an emission it cannot use rather than repairing it, and that
# refusal was leaving `run_genesis` as an unhandled exception: one refused pass
# in fifty aborted a genesis that was otherwise proceeding. Refusing the *item*
# is what the check is for. Ending the *run* was a consequence of where the
# exception was raised, not a decision — a refused pass produced nothing, which
# is not the same as the run being invalid.

class RefusingReasoner(StubReasoner):
    """Refuses chosen passes; delegates the rest to the deterministic stub.

    `refuse_on` holds 0-based pass indices, so a refusal can be placed anywhere
    in a run rather than only at its start — a refusal in the middle is the case
    that matters, because that is where a substrate already exists to be left
    alone.

    The refusal is the real seam's: `TurnReasoner` raises `EmissionError` for a
    reply with no words (R7 left that as the one thing a thought can be refused
    for, besides leaked think markup).
    """

    def __init__(self, refuse_on, **kwargs):
        super().__init__(**kwargs)
        self.refuse_on = set(refuse_on)
        self.passes = 0

    def think(self, memory, coordinate):
        index, self.passes = self.passes, self.passes + 1
        if index in self.refuse_on:
            raise EmissionError(
                "the model produced no text; refused rather than stored or spoken"
            )
        return super().think(memory, coordinate)


def test_a_refused_genesis_pass_is_a_pass_that_did_not_happen():
    # The strongest statement of "did not happen" available: the run with
    # refusals interleaved must be *indistinguishable* from the run without
    # them, pass for pass. It holds only because a refused pass leaves the
    # substrate untouched, so the next real pass reasons against exactly the
    # state its predecessor did — the refusal has no state to leak through.
    clean = instance(settling=0.6)
    clean_outcome = clean.run_genesis(max_iterations=40)

    refused = Orchestrator(
        reasoner=RefusingReasoner([1, 3, 4], settling=0.6),
        rng=np.random.default_rng(1),
    )
    refused_outcome = refused.run_genesis(max_iterations=40)

    assert refused_outcome.converged is clean_outcome.converged is True
    assert refused_outcome.iterations == clean_outcome.iterations
    assert refused_outcome.refusals == 3            # counted, never silent
    assert refused.state is clean.state is State.IDLE

    assert ([item.content for item in refused.substrate.items]
            == [item.content for item in clean.substrate.items])

    # And the refusals left no trace in the delta series convergence reads, so
    # they cannot have shifted the resting baseline it compares against. One
    # logged entry per pass that happened, and none per pass that did not.
    # `raw`, because that is the series `raw_resting_baseline` reads and so the
    # one a phantom entry would contaminate.
    logged = refused.log.with_tag(StateTag.GENESIS_ITERATION)
    assert len(logged) == refused_outcome.iterations
    assert [entry.raw for entry in logged] == [
        entry.raw for entry in clean.log.with_tag(StateTag.GENESIS_ITERATION)
    ]


def test_a_refused_genesis_pass_writes_nothing_at_all():
    # B2's whole point. The refusal is raised out of `reflect`, upstream of the
    # coordinate move and of `_write`, so this holds by construction rather than
    # by rollback — and the coordinate is checked as well as the store, because
    # a moved coordinate with no item written is exactly the half-happened pass
    # the refusal exists to prevent.
    cap = 6
    orchestrator = Orchestrator(
        reasoner=RefusingReasoner(range(cap), settling=0.6),
        rng=np.random.default_rng(1),
    )
    before = orchestrator.substrate.self_referential_emotion
    outcome = orchestrator.run_genesis(max_iterations=cap)

    assert outcome.refusals == cap
    assert outcome.iterations == 0
    assert not outcome.converged
    assert len(orchestrator.substrate) == 0
    assert orchestrator.log.with_tag(StateTag.GENESIS_ITERATION) == ()
    assert orchestrator.substrate.self_referential_emotion == before
    assert orchestrator.state is State.GENESIS      # no transition was fired


def test_exhausting_the_budget_on_refusals_is_not_failing_to_converge():
    # Both consume the whole budget and both report `converged=False`, so that
    # flag cannot separate them. A model emitting nothing usable and a reasoner
    # that genuinely never settles are different findings about different parts
    # of the system, and the outcome has to say which one happened.
    cap = 12
    nothing_usable = Orchestrator(
        reasoner=RefusingReasoner(range(cap), settling=0.6),
        rng=np.random.default_rng(1),
    ).run_genesis(max_iterations=cap)
    never_settles = instance(settling=1.0).run_genesis(max_iterations=cap)

    assert not nothing_usable.converged
    assert not never_settles.converged
    assert (nothing_usable.iterations, nothing_usable.refusals) == (0, cap)
    assert (never_settles.iterations, never_settles.refusals) == (cap, 0)


# ── §13 retrieval order reaches the prompt ──────────────────────────────────

class RecordingReasoner(StubReasoner):
    """A stub that keeps what `think` was actually handed.

    The inversion this catches lived entirely in the orchestrator-to-reasoner
    seam: `retrieval_bias` ranked correctly and its own tests passed, while the
    six items the prompt rendered were the six *lowest*-ranked. Nothing that
    tested either side in isolation could see it, so this test asserts across
    the seam. Since the revision the orchestrator chooses what a thought is given
    and the reasoner renders all of it as turns, so what `think` receives IS what
    the model would read.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rendered: list[tuple[str, ...]] = []

    def think(self, memory, coordinate):
        self.rendered.append(tuple(turn.text for turn in memory))
        return super().think(memory, coordinate)


def test_what_the_guard_surfaces_reaches_the_thought_as_her_own_lines_in_written_order():
    """Was `test_the_highest_biased_items_reach_the_prompt`, which pinned the guard's ORDER
    into the prompt. Since thinking became one stream (B1, ruled for production 2026-10-13)
    the guard and the floor still decide WHICH lines are in front of her; the order is the
    order she wrote them, and only her own lines are given."""
    reasoner = RecordingReasoner(settling=0.6)
    orchestrator = Orchestrator(reasoner=reasoner, rng=np.random.default_rng(3))
    orchestrator.run_genesis(max_iterations=12)
    for turn in range(10):
        orchestrator.take_turn(f"unrelated remark number {turn} about weather", 0.3)
    for _ in range(40):
        if orchestrator.escalate_silence():
            break
    assert orchestrator.state is State.IDLE

    # The scores the guard produces for this substrate, taken BEFORE the tick and
    # with the arguments `idle_tick` itself passes. Recomputing them afterwards (as
    # this test once did) reads a log the tick has already extended, so the drift
    # they are scored against is no longer the one the tick surfaced by — measured,
    # that flipped two items 0.0004 apart.
    from nyrel import config
    from nyrel.substrate.relevance import above_floor

    guard = orchestrator._guard
    items = orchestrator.substrate.items
    # The reading `idle_tick` itself uses: 7DS's reading of the whole substrate after the last
    # step (D-7DS, 2026-10-19).
    scored = guard.retrieval_bias(
        orchestrator.last_regulation, items, relevance=orchestrator._relevance())
    scores = [score for _, score in scored]
    expected = above_floor(items, scores)

    before = len(reasoner.rendered)
    orchestrator.idle_tick()

    # Across the seam: what the thought was given is HER OWN lines among what the guard
    # and the floor select, in the order she wrote them.
    hers = sorted((item for item in expected if item.origin.hers), key=lambda item: item.sequence)
    assert reasoner.rendered[before] == tuple(item.content for item in hers)
    assert hers, "the fixture must surface something of hers"
    lead = {item.content for item in items if not item.origin.hers}
    assert lead and not lead & set(reasoner.rendered[before])
    shown = sorted(score for score in scores if score > config.RELEVANCE_NOISE_FLOOR)
    withheld = [score for score in scores if score <= config.RELEVANCE_NOISE_FLOOR]
    assert shown and withheld, "the fixture must both surface and withhold something"
    assert len(expected) == len(shown) and min(shown) > max(withheld)


# `test_reflect_reads_the_tail_which_is_why_order_matters` was here. It pinned that the
# REASONER rendered the last six of what it was handed. Since the revision the reasoner
# renders everything it is given and the orchestrator chooses; the tail contract that
# survives is "when the context is full the oldest turns leave", pinned in
# tests/test_turn_reasoner.py, and `test_the_highest_biased_items_reach_the_prompt` above
# still asserts across the seam on what a thought actually receives.


# ── Pre-audio audit fixes (§18.46, §18.47) ──────────────────────────────────

def test_the_self_referential_side_moves_on_a_conversational_turn():
    """§6 step 3's second clause, which never happened.

    Only `main_emotion` moved on a turn, so the self-referential side moved
    during genesis and idle alone — and since Micro-AI #3 does not run during
    ACTIVE (§18.47), that meant it did not move during conversation at all.
    """
    orchestrator = instance(settling=0.6)
    orchestrator.run_genesis(max_iterations=12)

    before = orchestrator.substrate.self_referential_emotion
    orchestrator.take_turn("something they said about themselves", 0.3)
    assert orchestrator.substrate.self_referential_emotion != before


def test_the_self_referential_move_is_proportional_not_switched():
    """No branch and no threshold: measured self-reference scales the blend continuously.

    Asserted across the full range rather than at two points, because a
    threshold hiding in the middle would pass a two-point test. The measurement
    itself is `measured_self_reference` (tests/test_weighting.py); here it is
    replaced at the orchestrator's own seam so the whole range can be swept —
    before the revision the stub summariser supplied the grade (R1 removed it).
    """
    moves = []
    for grade in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        orchestrator = Orchestrator(
            reasoner=StubReasoner(settling=0.6),
            rng=np.random.default_rng(3),
        )
        orchestrator.run_genesis(max_iterations=12)
        orchestrator._self_reference = lambda text, grade=grade: grade
        before = orchestrator.substrate.self_referential_emotion
        orchestrator.take_turn("a remark about assorted separate matters", 0.3)
        after = orchestrator.substrate.self_referential_emotion
        moves.append(before.distance_to(after))

    assert moves[0] == pytest.approx(0.0)        # grade 0 leaves it untouched
    assert moves == sorted(moves)                # monotone in the grade
    assert moves[-1] > moves[0]                  # and it genuinely separates

    # Continuity: no step larger than the whole range would allow if the
    # relationship were a switch rather than a blend.
    steps = [b - a for a, b in zip(moves, moves[1:])]
    assert max(steps) < moves[-1] * 0.75


def test_no_evidence_of_self_reference_moves_nothing_and_is_not_zero():
    """R6: with no memory there is nothing to measure against — absent, not 0.0."""
    orchestrator = instance()
    assert orchestrator._self_reference("anything at all") is None     # an empty store
    before = orchestrator.substrate.self_referential_emotion
    orchestrator.take_turn("anything at all", 0.3)
    assert orchestrator.substrate.self_referential_emotion == before


def test_silence_escalation_discards_the_outstanding_prediction():
    """§18.48. Escalation moves `main_emotion` on every attempt, so a decision
    left pending settles against a coordinate that activity it was never about
    displaced. Measured before the fix: a decision recorded on turn 4 survived
    three escalation attempts and five idle ticks."""
    orchestrator = instance(settling=0.6)
    orchestrator.run_genesis(max_iterations=12)
    for index in range(3):
        orchestrator.take_turn(f"remark {index} about separate matters", 0.3)

    assert orchestrator.cycle.pending is not None      # a real prediction stands
    orchestrator.escalate_silence()
    assert orchestrator.cycle.pending is None


def test_the_discard_happens_at_the_transition_not_per_attempt():
    # The rule is "the conversation ended", not "escalation happened again", so
    # a second attempt must not be a second discard of something new.
    orchestrator = instance(settling=0.6)
    orchestrator.run_genesis(max_iterations=12)
    orchestrator.take_turn("hello there", 0.3)
    converged = orchestrator.escalate_silence()

    for _ in range(3):
        if converged:                   # escalation may settle on its first attempt
            break
        converged = orchestrator.escalate_silence()
    assert orchestrator.cycle.pending is None

    # And a returning user starts a fresh chain rather than inheriting one.
    orchestrator.take_turn("i am back", 0.3)
    assert orchestrator.cycle.pending is not None


# ── Silence escalation as a continuous bias (§18.49) ────────────────────────

def test_no_attempt_counter_exists_to_branch_on():
    """The strongest of the three checks, and structural rather than behavioural.

    §6 asks for "a distinct marker per consecutive attempt", and the obvious
    implementation is `if attempt == 1 ... elif attempt == 2` — a discrete
    switch between behavioural modes producing scripted-equivalent output. The
    counter was deleted so that branch cannot be written: there is no value to
    test. Asserted rather than trusted, because a counter is easy to reintroduce.
    """
    orchestrator = instance()
    assert not hasattr(orchestrator, "silence_attempts")
    assert not hasattr(orchestrator, "_silence_attempts")

    # And no branch selecting between modes by count exists in the escalation
    # path. Checked structurally rather than by string search: no `if` in
    # `escalate_silence` compares anything against a number.
    tree = ast.parse(textwrap.dedent(inspect.getsource(Orchestrator.escalate_silence)))
    numeric_branches = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.If)
        for comparison in ast.walk(node.test)
        if isinstance(comparison, ast.Constant)
        and isinstance(comparison.value, (int, float))
        and not isinstance(comparison.value, bool)
    ]
    assert numeric_branches == []


def test_silence_pressure_is_continuous_and_never_arrives():
    # Saturating, so no length of silence crosses a point. Swept across four
    # orders of magnitude rather than at two points.
    orchestrator = instance()
    orchestrator.run_genesis(max_iterations=8)
    orchestrator.take_turn("something", 0.3)

    entry = orchestrator.log.with_tag(StateTag.NORMAL_TURN)[-1]
    values = []
    for elapsed in (0.0, 1.0, 5.0, 15.0, 30.0, 60.0, 300.0, 3000.0):
        object.__setattr__(entry, "timestamp", time.time() - elapsed)
        values.append(orchestrator._silence_pressure())

    assert values[0] == pytest.approx(0.0, abs=1e-3)   # a turn just happened
    assert values == sorted(values)                    # monotone in elapsed time
    assert max(values) < 1.0                           # and never arrives
    assert values[4] == pytest.approx(0.5, abs=0.05)   # half at the scale


def test_the_escalation_bias_has_no_step():
    """A threshold hiding mid-range passes a two-point test, so this sweeps.

    The bias reorders what surfaces; the ordering is scored continuously, so the
    scores must move continuously with pressure rather than jumping.
    """
    orchestrator = instance(settling=0.6)
    orchestrator.run_genesis(max_iterations=12)
    for index in range(6):
        orchestrator.take_turn(f"remark {index} about separate things", 0.3)

    items = list(orchestrator.substrate.items)
    curves = []
    for pressure in [step / 20 for step in range(21)]:
        curves.append([
            (1.0 - pressure) + pressure * item.self_referentiality
            for item in items
        ])

    for column in zip(*curves):
        steps = [abs(b - a) for a, b in zip(column, column[1:])]
        assert max(steps) < 0.1          # no jump; the whole range spans <= 1
    # At zero pressure every item scores identically, so ordering is untouched.
    assert len(set(round(value, 9) for value in curves[0])) == 1


def test_the_stub_settles_through_what_it_says_and_emits_no_coordinate():
    """§18.40: a number measured through a test double measures the double.

    Before the revision the stub settled by emitting a coordinate that stepped
    toward a fixed point. R7 removed emitted coordinates, so the stub now settles
    the only way a text-only reasoner can: its thoughts repeat. `settling` is the
    share of each thought that is new, shrinking pass by pass; at 1.0 every
    thought is wholly new, which is the never-settling reasoner.
    """
    coordinate = PADCoordinate(0.1, 0.2, 0.3)

    def new_words(settling, passes=6):
        """Per pass, how many of the thought's words had never been said before."""
        reasoner, seen, counts = StubReasoner(settling=settling), set(), []
        for _ in range(passes):
            reasoned = reasoner.think([], coordinate)
            assert not hasattr(reasoned, "pad")                 # words only (R7)
            words = reasoned.text.split()
            assert len(words) == StubReasoner.LENGTH
            counts.append(sum(word not in seen for word in words))
            seen.update(words)
        return counts

    never = new_words(1.0)
    assert never == [StubReasoner.LENGTH] * len(never)          # wholly new, every pass
    settling = new_words(0.5)
    assert settling == sorted(settling, reverse=True)           # less new each pass
    assert settling[0] == StubReasoner.LENGTH and settling[-1] <= 1

    # and the property that distinction exists to produce still holds
    exhausted = instance(settling=1.0).run_genesis(max_iterations=40)
    assert exhausted.iterations == 40
    assert not exhausted.converged
