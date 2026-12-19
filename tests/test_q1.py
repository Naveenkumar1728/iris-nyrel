"""Q1 — her emotion in a situation is a blend, not a switch — and the thought-arousal bug. No model.

    emotion = saturate( c * M  +  (1 - c) * (N + variation + reflex)  +  loudness )

`c` match strength, `M` her memory's emotion, `N` her READ reaction (her current emotion when
there is no reading), `variation` temperament plus the moment's variation. Pinned here:

* the feedback bug of 2026-09-30 (a thought's reflex added to its own output) stays fixed;
* each term carries the weight the ruling gives it, continuously;
* the two randomness magnitudes are ABSENT unless passed, and production passes none;
* a missing reading is counted, a malformed one refused — never repaired;
* a characterisation, for the lead, of what the convergence rule does with a noisy reaction.

Every magnitude in this file is a provisional test value, not a production value.
"""

import ast
import pathlib

import numpy as np
import pytest

from nyrel import config
from nyrel.eal.instance import EALInstance
from nyrel.emotion.pad import NEUTRAL, PADCoordinate, saturate
from nyrel.llm.turns import TurnReasoner
from nyrel.qc.log import StateTag
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import StubReasoner
from nyrel.substrate.items import Origin
from nyrel.substrate.store import Substrate

REPO = pathlib.Path(__file__).resolve().parent.parent
READ = PADCoordinate(-0.62, 0.21, 0.44)            # a reading: pole units, arbitrary
MOOD = PADCoordinate(0.33, -0.18, -0.27)           # her current emotion: arbitrary, distinct
PROVISIONAL_TEMPERAMENT = 0.11                     # test values only — see the module docstring
PROVISIONAL_MOMENT = 0.07


def instance(reasoner=None, seed=4, **kwargs):
    return Orchestrator(reasoner=reasoner or StubReasoner(settling=0.6),
                        rng=np.random.default_rng(seed), **kwargs)


def arousal_trace(orchestrator):
    return [e.self_referential_emotion.arousal
            for e in orchestrator.log.with_tag(StateTag.GENESIS_ITERATION)]


# ── the feedback bug (step 2) ───────────────────────────────────────────────

def test_a_thought_is_decided_from_her_consolidated_pattern_not_from_the_last_thought():
    """Root cause, asserted at the seam: what `_think` hands `decide` as her current emotion."""
    orchestrator = instance(StubReasoner(settling=1.0))
    handed = []
    real = orchestrator._monologue.decide

    def spy(content, current, *args, **kwargs):
        handed.append(current)
        return real(content, current, *args, **kwargs)

    orchestrator._monologue.decide = spy
    orchestrator.run_genesis(max_iterations=6)
    assert len(handed) == 6
    assert all(current == orchestrator.consolidation.coordinate for current in handed)
    # ...and it is NOT the moving self-referential emotion, which is what the bug handed in.
    assert orchestrator.substrate.self_referential_emotion != orchestrator.consolidation.coordinate


def test_the_orienting_reflex_no_longer_accumulates_across_thoughts():
    """With no reading at all, each thought is 'her mood, a little more aroused' — once.
    Before the fix: 0.04 -> 0.54 -> 0.93 -> 0.99 -> 0.995, whatever she thought."""
    orchestrator = instance(StubReasoner(settling=1.0, reads=False))
    start = orchestrator.consolidation.coordinate.arousal
    orchestrator.run_genesis(max_iterations=8)
    trace = arousal_trace(orchestrator)
    assert len(trace) >= 5
    assert max(trace) <= start + config.EAL_NOVELTY_AROUSAL_GAIN + 1e-9
    assert trace[3] <= trace[0] + 1e-9             # it does not climb


def test_micro_ai_3_sees_each_thought_as_soon_as_it_is_written():
    orchestrator = instance(StubReasoner(settling=0.3))
    confidences = []
    real = orchestrator._monologue.decide

    def spy(*args, **kwargs):
        applied = real(*args, **kwargs)
        confidences.append(applied.confidence)
        return applied

    orchestrator._monologue.decide = spy
    orchestrator.run_genesis(max_iterations=4)
    assert confidences[0] == 0.0                    # nothing before the first thought
    assert all(c > 0.0 for c in confidences[1:])    # before the fix: 0.0 on every pass


# ── the blend, term by term ─────────────────────────────────────────────────

def fresh():
    return EALInstance(view_position=0.0, eps=0.5, min_samples=99)


def familiar():
    """An instance holding one memory the test sentence matches exactly."""
    eal = fresh()
    substrate = Substrate()
    substrate.write("the gate was left open", PADCoordinate(0.7, 0.1, -0.2), 0.12, Origin.LEAD,
                    0.3, self_reference=None, reaction=READ * 0.8)
    eal.ingest(substrate)
    return eal


def test_with_nothing_remembered_the_emotion_is_her_read_reaction_and_no_reflex_on_top():
    """B5: a reading already holds her arousal at the unfamiliar thing; the orienting reflex
    is not added to it. (Before B5 this expected READ.arousal + EAL_NOVELTY_AROUSAL_GAIN.)"""
    applied = fresh().decide("the gate was left open", MOOD, 0.3, None,
                             reaction=READ, variation=None)
    assert applied.confidence == 0.0
    assert applied.pad.to_array() == pytest.approx(saturate(READ).to_array())
    assert applied.reaction == READ


def test_the_reflex_is_kept_exactly_when_nothing_was_read():
    """B5's other half, on one situation: the two paths differ by the reflex and by nothing
    else when the level they start from is the same."""
    eal = fresh()
    read = eal.decide("the gate was left open", MOOD, 0.3, None, reaction=MOOD, variation=None)
    unread = eal.decide("the gate was left open", MOOD, 0.3, None, reaction=None, variation=None)
    assert read.pad.to_array() == pytest.approx(saturate(MOOD).to_array())
    assert unread.pad.arousal == pytest.approx(
        saturate(MOOD + PADCoordinate(0.0, config.EAL_NOVELTY_AROUSAL_GAIN, 0.0)).arousal)
    assert unread.pad.arousal > read.pad.arousal
    assert unread.pad.pleasure == pytest.approx(read.pad.pleasure)


def test_loudness_still_raises_arousal_when_a_reaction_was_read():
    """B5 removes the unfamiliarity reflex under a reading, not the loudness reflex: loudness
    is heard, and the reading of the words cannot contain it. (My reading of B5 — flagged.)"""
    eal = fresh()
    quiet = eal.decide("the gate was left open", MOOD, 0.3, None, reaction=READ, variation=None)
    loud = eal.decide("the gate was left open", MOOD, 0.3, None, arousal_bias=0.23,
                      reaction=READ, variation=None)
    assert loud.pad.arousal == pytest.approx(
        saturate(PADCoordinate(READ.pleasure, READ.arousal + 0.23, READ.dominance)).arousal)
    assert loud.pad.arousal > quiet.pad.arousal


def test_with_no_reading_her_current_emotion_stands_in_as_before_q1():
    applied = fresh().decide("the gate was left open", MOOD, 0.3, None,
                             reaction=None, variation=None)
    expected = saturate(PADCoordinate(
        MOOD.pleasure, MOOD.arousal + config.EAL_NOVELTY_AROUSAL_GAIN, MOOD.dominance))
    assert applied.pad.to_array() == pytest.approx(expected.to_array())
    assert applied.reaction is None


def test_the_reading_counts_for_less_as_the_situation_grows_familiar():
    """Weighted by novelty, continuously: the same reading moves a familiar situation less."""
    # The reading is part of the match signature too (D1(b)), by its DIRECTION. So the two
    # readings compared here point the same way and differ only in size: the match is the
    # same in both, and only the reading's share of the emotion is being measured.
    step = READ.pleasure * 0.5

    def shift(eal):
        quiet = eal.decide("the gate was left open", MOOD, 0.3, None,
                           reaction=READ * 0.5, variation=None)
        pushed = eal.decide("the gate was left open", MOOD, 0.3, None,
                            reaction=READ, variation=None)
        assert pushed.confidence == pytest.approx(quiet.confidence)
        return pushed.pad.pleasure - quiet.pad.pleasure, quiet.confidence

    novel_shift, novel_c = shift(fresh())
    known_shift, known_c = shift(familiar())
    assert novel_c == 0.0 and 0.5 < known_c < 1.0
    assert novel_shift == pytest.approx(step, abs=0.01)
    assert known_shift == pytest.approx(step * (1.0 - known_c), abs=0.01)
    assert abs(known_shift) < abs(novel_shift)


def test_variation_rides_on_the_unfamiliar_share():
    bump = PADCoordinate(0.0, 0.0, 0.2)
    for eal in (fresh(), familiar()):
        base = eal.decide("the gate was left open", MOOD, 0.3, None, reaction=READ, variation=None)
        varied = eal.decide("the gate was left open", MOOD, 0.3, None, reaction=READ, variation=bump)
        assert varied.pad.dominance - base.pad.dominance == pytest.approx(
            0.2 * (1.0 - base.confidence), abs=0.01)


def test_decide_draws_nothing_itself():
    """EAL stays classical and deterministic: the same inputs give the same emotion."""
    eal = familiar()
    one = eal.decide("the gate was left open", MOOD, 0.3, None, reaction=READ, variation=None)
    two = eal.decide("the gate was left open", MOOD, 0.3, None, reaction=READ, variation=None)
    assert one.pad == two.pad


def test_a_reading_past_a_pole_is_bounded_once_at_the_end_not_clamped_on_the_way_in():
    extreme = PADCoordinate(1.6, 0.0, -1.4)
    applied = fresh().decide("x", MOOD, 0.3, None, reaction=extreme, variation=None)
    assert applied.reaction == extreme                       # carried as read
    assert -1.0 <= applied.pad.dominance < -0.9 and 0.9 < applied.pad.pleasure <= 1.0


# ── through the orchestrator ────────────────────────────────────────────────

def test_the_reading_is_stored_on_what_she_took_in_and_not_on_her_reply():
    reasoner = StubReasoner(settling=0.6)
    orchestrator = instance(reasoner)
    orchestrator.run_genesis(max_iterations=3)
    orchestrator.take_turn("the gate was left open", 0.3)
    thought = orchestrator.substrate.items[0]
    lead, hers = orchestrator.substrate.items[-2:]
    assert lead.reaction == reasoner.react("the gate was left open")
    assert thought.reaction == reasoner.react(thought.content)
    assert hers.origin is Origin.EAL_CONVERSATIONAL and hers.reaction is None
    assert orchestrator.unread == 0


def test_a_missing_reading_is_counted_every_time():
    orchestrator = instance(StubReasoner(settling=0.6, reads=False))
    orchestrator.run_genesis(max_iterations=3)
    thoughts = len(orchestrator.substrate)
    orchestrator.take_turn("the gate was left open", 0.3)
    assert orchestrator.unread == thoughts + 1
    assert all(item.reaction is None for item in orchestrator.substrate.items)


def test_temperament_is_drawn_once_and_absent_by_default():
    plain = instance()
    assert plain.temperament is None

    tempered = instance(temperament_scale=PROVISIONAL_TEMPERAMENT)
    drawn = tempered.temperament
    assert drawn is not None and drawn != NEUTRAL
    tempered.run_genesis(max_iterations=4)
    tempered.take_turn("the gate was left open", 0.3)
    assert tempered.temperament is drawn                       # the same object, for life
    # Adding the draw moved nobody's starting coordinate: it comes after the start is drawn.
    assert tempered.consolidation.coordinate == plain.consolidation.coordinate


def test_with_no_magnitude_set_no_random_number_is_spent():
    """Absent means absent: an unset magnitude draws nothing, at birth or at any decision."""
    def run(**kwargs):
        rng = np.random.default_rng(4)
        orchestrator = Orchestrator(reasoner=StubReasoner(settling=0.6), rng=rng, **kwargs)
        orchestrator.take_turn("the gate was left open", 0.3)
        orchestrator.escalate_silence()
        return rng.random()

    reference = np.random.default_rng(4)
    from nyrel.runtime.seed import jittered_start
    jittered_start(reference)
    assert run() == reference.random()
    assert run(moment_scale=PROVISIONAL_MOMENT) != run()


def test_two_births_differ_in_temperament_and_it_shows_where_she_has_no_memory():
    first = instance(seed=11, temperament_scale=PROVISIONAL_TEMPERAMENT)
    second = instance(seed=12, temperament_scale=PROVISIONAL_TEMPERAMENT)
    assert first.temperament != second.temperament
    a = first.take_turn("the gate was left open", 0.3).applied
    b = second.take_turn("the gate was left open", 0.3).applied
    assert a.reaction == b.reaction                              # same words, same reading
    assert a.pad != b.pad                                        # different temperaments


def test_moment_variation_differs_from_decision_to_decision():
    orchestrator = instance(moment_scale=PROVISIONAL_MOMENT)
    first, second = orchestrator._variation(), orchestrator._variation()
    assert first is not None and first != second
    assert instance()._variation() is None


@pytest.mark.parametrize("scale", [-0.1, float("nan"), float("inf")])
def test_a_malformed_magnitude_is_refused(scale):
    with pytest.raises(ValueError, match="scale"):
        instance(temperament_scale=scale)
    with pytest.raises(ValueError, match="scale"):
        instance(moment_scale=scale)


def test_the_production_entry_point_sets_no_randomness_magnitude():
    """The lead has not ruled on a magnitude, so `app.build()` must not carry one."""
    tree = ast.parse((REPO / "app" / "main.py").read_text(encoding="utf-8"))
    names = {node.arg for node in ast.walk(tree) if isinstance(node, ast.keyword)}
    assert not names & {"temperament_scale", "moment_scale"}


# ── the reading at the reasoner seam ────────────────────────────────────────

class Reading:
    steers = True
    reads = True

    def __init__(self, reading):
        self._reading = reading

    def read_reaction(self, text):
        return self._reading


def test_a_backend_that_cannot_read_gives_no_reading():
    class Blind:
        steers = True

    assert TurnReasoner(Blind()).react("anything") is None


def test_a_reading_comes_through_unchanged_even_past_a_pole():
    assert TurnReasoner(Reading((1.37, -0.2, 0.05))).react("x") == PADCoordinate(1.37, -0.2, 0.05)


@pytest.mark.parametrize("bad", [(0.2, float("nan"), 0.1), (0.2, 0.1), (0.2, float("inf"), 0.1),
                                 None, ("a", "b", "c")])
def test_a_malformed_reading_is_refused_and_counted_not_repaired(bad):
    reasoner = TurnReasoner(Reading(bad))
    assert reasoner.react("x") is None
    assert reasoner.refusals_by_kind == {"reading_refused": 1}


# ── a characterisation, for the lead ────────────────────────────────────────

class NoisyReader(StubReasoner):
    """Never repeats a word, and its reaction to each thought is unrelated to the last one:
    the hash reading for everything, including its own thoughts."""

    def react(self, text):
        self._own.clear()
        return super().react(text)


def test_a_reasoner_that_never_settles_no_longer_converges_on_one_chance_dip():
    """B3 (2026-10-02). This was `test_CHARACTERISATION_the_convergence_rule_fires_on_one_low_
    delta`: a reasoner that never repeats a word and reacts irregularly "converged" at pass 13
    on one delta that happened to be small. The lead ruled that settling must hold over a run
    and that the delta carry how new each write is. With both, it runs to the cap."""
    orchestrator = instance(NoisyReader(settling=1.0), seed=1)
    outcome = orchestrator.run_genesis(max_iterations=40)
    assert not outcome.converged and outcome.iterations == 40


def test_the_hold_alone_refuses_the_chance_dip_even_without_the_newness_term():
    """The two halves of B3 separately. Strip the newness component out of that same run's
    deltas, which gives back the series the old rule judged: it still has its one chance low
    pass, and the hold still does not call it settling."""
    from nyrel.qc.convergence import settled
    from nyrel.qc.log import DeltaEntry, DeltaLog

    orchestrator = instance(NoisyReader(settling=1.0), seed=1)
    orchestrator.run_genesis(max_iterations=40)
    replayed, lows, settlings = DeltaLog(), [], []
    for entry in orchestrator.log.with_tag(StateTag.GENESIS_ITERATION):
        raw = list(entry.raw)
        raw[13] = 0.0                                              # the newness component
        replayed._entries.append(DeltaEntry(
            timestamp=entry.timestamp, tag=entry.tag, magnitude=entry.magnitude, raw=tuple(raw),
            main_emotion=entry.main_emotion,
            self_referential_emotion=entry.self_referential_emotion,
            self_referentiality_mean=entry.self_referentiality_mean,
            measures_arrival=entry.measures_arrival))
        reading = settled(replayed, config.CONVERGENCE_K_GENESIS)
        lows.append(reading.low)
        settlings.append(reading.settled)
    assert any(lows)                       # the chance dip is still there...
    assert not any(settlings)              # ...and it is not settling
