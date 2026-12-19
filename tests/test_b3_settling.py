"""B3 and B4 (lead's rulings, 2026-10-02). No model.

B3 — settling must HOLD over a run of passes whose length is measured from her own log, and
the QC delta carries a "how new is this write" term. The QC delta still alone decides (Q3).
B4 — familiarity strength is her memory match ("have I held this?"); model likelihood is a
diagnostic and decides nothing.

Pinned here:
* one low delta is low and is NOT settling; lows settle once the unbroken run of them is as
  long as everything before it in the stretch — and that length is nowhere written down;
* a pass's own low reading is recomputed from the log exactly as it was taken at the time;
* `held` is 1 for words she holds, 0 with no memory, between otherwise, and ignores the
  situation (her mood when the words arrived);
* every write's newness reaches the state vector, the weight probe, and the persisted store —
  and nothing is counted for a pass that did not happen.

Every magnitude below is a fixture value chosen to sit clearly on one side of a comparison.
"""

import inspect
import json

import numpy as np
import pytest

from nyrel import config
from nyrel.emotion.pad import PADCoordinate
from nyrel.llm.emission import EmissionError
from nyrel.qc.convergence import Settling, check_convergence, settled
from nyrel.qc.delta import StateDelta
from nyrel.qc.log import DeltaLog, StateTag
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import Reasoned, StubReasoner
from nyrel.substrate import persistence
from nyrel.substrate.items import Origin
from nyrel.substrate.relevance import held
from nyrel.substrate.store import STATE_DIMENSIONS, Substrate

K = 0.5
NEWNESS = 13                                   # its index in the state vector
HIGH, LOW = 1.0, 0.2                           # LOW is under K x any average containing a HIGH


def record(log, magnitude, tag=StateTag.GENESIS_ITERATION, arrival=False, content=True):
    """One logged pass of raw magnitude `magnitude`. The change sits in a content component,
    or — `content=False` — in a PAD component only (a delta with nothing written in it)."""
    raw = np.zeros(STATE_DIMENSIONS)
    raw[-1 if content else 0] = magnitude
    log.record(StateDelta(raw=raw, normalized=raw, magnitude=magnitude), tag,
               measures_arrival=arrival)


def log_of(magnitudes, tag=StateTag.GENESIS_ITERATION):
    log = DeltaLog()
    for magnitude in magnitudes:
        record(log, magnitude, tag)
    return log


# ── the hold ────────────────────────────────────────────────────────────────

def test_one_low_pass_is_low_and_is_not_settling():
    reading = settled(log_of([HIGH] * 6 + [LOW]), K)
    assert reading.low and reading.run == 1 and reading.stretch == 7
    assert not reading.settled


def test_lows_settle_once_they_have_held_as_long_as_what_came_before():
    assert not settled(log_of([HIGH, HIGH, LOW]), K).settled          # 1 low after 2
    held_two = settled(log_of([HIGH, HIGH, LOW, LOW]), K)             # 2 low after 2
    assert held_two.settled and held_two.run == 2 and held_two.stretch == 4


@pytest.mark.parametrize("unsettled", [3, 5, 12])
def test_the_run_length_comes_from_the_log_and_is_written_nowhere(unsettled):
    """After 3 unsettled passes 3 lows settle; after 12 it takes 12. No count in the code."""
    assert not settled(log_of([HIGH] * unsettled + [LOW] * (unsettled - 1)), K).settled
    assert settled(log_of([HIGH] * unsettled + [LOW] * unsettled), K).settled


def test_a_broken_run_counts_for_nothing():
    reading = settled(log_of([HIGH, HIGH, LOW, HIGH, LOW]), K)
    assert reading.low and reading.run == 1 and not reading.settled
    # It has to earn the whole stretch again, the broken low included.
    assert not settled(log_of([HIGH, HIGH, LOW, HIGH, LOW, LOW, LOW]), K).settled
    assert settled(log_of([HIGH, HIGH, LOW, HIGH, LOW, LOW, LOW, LOW]), K).settled


def test_a_stretch_is_the_tail_of_the_log_with_one_tag():
    """A silence is not asked to outlast the conversation before it: ten turns, then two
    silence thoughts of which the second is low. The stretch is the silence."""
    log = log_of([HIGH] * 10, tag=StateTag.NORMAL_TURN)
    record(log, 0.9, StateTag.SILENCE_ATTEMPT)
    assert not settled(log, K).low
    record(log, LOW, StateTag.SILENCE_ATTEMPT)
    reading = settled(log, K)
    assert reading.stretch == 2 and reading.run == 1 and reading.settled


def test_the_first_pass_of_a_life_counts_as_a_pass_but_is_never_low():
    """It measured state arriving (§18.88): out of the average, in the stretch."""
    log = DeltaLog()
    record(log, 5.0, arrival=True)
    record(log, HIGH)
    record(log, 0.3)
    assert not settled(log, K).settled                 # 1 low after 2 passes
    record(log, LOW)
    reading = settled(log, K)
    assert reading.stretch == 4 and reading.run == 2 and reading.settled


def test_each_pass_is_judged_from_the_log_exactly_as_it_was_judged_at_the_time():
    rng = np.random.default_rng(7)
    magnitudes = rng.uniform(0.05, 1.0, 60)
    log, then, now = DeltaLog(), [], []
    for magnitude in magnitudes:
        record(log, float(magnitude))
        then.append(check_convergence(float(magnitude), log, K).low)
        now.append(settled(log, K).low)
    assert then == now and any(then) and not all(then)


def test_a_delta_with_nothing_written_in_it_is_not_low():
    log = log_of([HIGH] * 4)
    record(log, 1e-6, content=False)
    assert not settled(log, K).low


def test_an_empty_log_has_not_settled_and_a_bad_k_or_window_is_refused():
    assert settled(DeltaLog(), K) == Settling(low=False, run=0, stretch=0, settled=False)
    with pytest.raises(ValueError):
        settled(log_of([HIGH]), 0.0)
    with pytest.raises(ValueError):
        settled(log_of([HIGH]), K, window=0)


def test_settling_reads_the_log_and_k_and_nothing_else():
    """Q3 holds under B3: the decision takes the delta log, k, a window. No text, no model."""
    assert list(inspect.signature(settled).parameters) == ["log", "k", "window"]


# ── B4: have I held this? ───────────────────────────────────────────────────

FELT = PADCoordinate(0.41, -0.22, 0.63)            # a reading, arbitrary
OTHER = PADCoordinate(-0.37, 0.55, -0.12)          # another, pointing elsewhere
VECTOR = ((3, 0.6), (40, 0.8))                     # unit-length content vectors, arbitrary
UNLIKE = ((7, 1.0),)
PARTLY = ((3, 0.6), (41, 0.8))


def holding(*entries):
    substrate = Substrate()
    for vector, reaction in entries:
        substrate.write("words", PADCoordinate(0.1, 0.2, -0.3), 0.37, Origin.EAL_MONOLOGUE, None,
                        content_vector=vector, self_reference=None, reaction=reaction)
    return substrate.items


def test_with_no_memory_nothing_is_held():
    assert held(VECTOR, FELT, ()) == 0.0


def test_words_she_holds_are_held_fully_whatever_her_mood_was():
    """The stored item's emotion (0.1, 0.2, -0.3) plays no part: the question is about the
    words and how they felt. Q1's match strength, which compares the situation too, gave
    0.62 for a word-for-word repeat in the first stream run."""
    assert held(VECTOR, FELT, holding((VECTOR, FELT))) == pytest.approx(1.0)


def test_the_closest_memory_answers_not_the_average():
    items = holding((UNLIKE, OTHER), (VECTOR, FELT), (UNLIKE, OTHER))
    assert held(VECTOR, FELT, items) == pytest.approx(1.0)


def test_unlike_words_are_barely_held_and_partly_alike_words_partly():
    nothing_alike = held(VECTOR, FELT, holding((UNLIKE, FELT)))
    partly = held(VECTOR, FELT, holding((PARTLY, FELT)))
    assert 0.0 < nothing_alike < partly < 1.0


def test_the_same_words_felt_differently_are_held_less():
    assert held(VECTOR, OTHER, holding((VECTOR, FELT))) < 1.0
    # ...and a memory that was never read is compared on its words alone.
    assert held(VECTOR, OTHER, holding((VECTOR, None))) == pytest.approx(1.0)


def test_a_likelihood_the_reasoner_reports_changes_no_newness():
    """B4: likelihood is a diagnostic. Two reasoners saying the same words while reporting
    very different likelihoods leave the same newness total and the same deltas."""
    from nyrel.llm.confidence import GenerationTrace

    class Reporting(StubReasoner):
        def __init__(self, logprob):
            super().__init__(settling=0.6)
            self._logprob = logprob

        def think(self, memory, coordinate):
            reasoned = super().think(memory, coordinate)
            tokens = tuple(reasoned.text.split())
            return Reasoned(text=reasoned.text, trace=GenerationTrace(
                reply=reasoned.text, tokens=tokens,
                logprob_chosen=tuple(self._logprob for _ in tokens),
                entropy_nats=tuple(-self._logprob for _ in tokens)))

    runs = []
    for logprob in (-0.05, -7.5):
        orchestrator = Orchestrator(reasoner=Reporting(logprob), rng=np.random.default_rng(3))
        outcome = orchestrator.run_genesis(max_iterations=12)
        runs.append((outcome, orchestrator.substrate.newness,
                     [e.raw for e in orchestrator.log.entries]))
    assert runs[0] == runs[1]


# ── the newness term ────────────────────────────────────────────────────────

def test_the_newness_total_is_a_component_of_the_state_vector():
    substrate = Substrate()
    assert substrate.snapshot().to_array()[NEWNESS] == 0.0
    substrate.add_newness(0.73)
    substrate.add_newness(0.11)
    assert substrate.newness == pytest.approx(0.84)
    assert substrate.snapshot().to_array()[NEWNESS] == pytest.approx(0.84)


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf")])
def test_a_newness_outside_its_range_is_refused_not_clamped(bad):
    substrate = Substrate()
    with pytest.raises(ValueError, match="newness"):
        substrate.add_newness(bad)
    assert substrate.newness == 0.0


def test_a_pending_write_is_probed_with_its_own_newness():
    substrate = Substrate()
    substrate.add_newness(0.4)
    projected = substrate.projected_snapshot(VECTOR, newness=0.35)
    assert projected.to_array()[NEWNESS] == pytest.approx(0.75)
    assert substrate.newness == pytest.approx(0.4)             # projecting counts nothing


def test_the_total_survives_a_save_and_a_store_without_one_is_refused(tmp_path):
    substrate = Substrate()
    substrate.write("words", PADCoordinate(0.1, 0.2, -0.3), 0.37, Origin.EAL_MONOLOGUE, None,
                    content_vector=VECTOR, self_reference=None, reaction=FELT)
    substrate.add_newness(0.62)
    path = tmp_path / "store.json"
    persistence.save(substrate, path, encoder_identity="fixture")
    assert persistence.load(path, encoder_identity="fixture").newness == pytest.approx(0.62)

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["format_version"] = 5
    del payload["newness"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        persistence.load(path, encoder_identity="fixture")


class Repeating(StubReasoner):
    """Says something new twice, then the same thing every time."""

    def think(self, memory, coordinate):
        reasoned = super().think(memory, coordinate)
        if self._said() >= 3:
            return Reasoned(text=self._fixed)      # and `react` gives it its first reading again
        self._fixed = reasoned.text
        return reasoned


def passes(orchestrator):
    return orchestrator.log.with_tag(StateTag.GENESIS_ITERATION)


def test_a_pass_that_writes_what_she_holds_adds_almost_no_newness():
    orchestrator = Orchestrator(reasoner=Repeating(settling=1.0), rng=np.random.default_rng(2))
    orchestrator.run_genesis(max_iterations=6)
    newness = [entry.raw[NEWNESS] for entry in passes(orchestrator)]
    assert newness[0] == pytest.approx(1.0)                    # nothing held before the first
    assert newness[1] > 0.5                                    # a second, different thought
    assert all(value < 0.05 for value in newness[2:])          # the repeats


def test_a_reasoner_that_keeps_saying_new_things_keeps_its_delta_up_and_does_not_settle():
    orchestrator = Orchestrator(reasoner=StubReasoner(settling=1.0), rng=np.random.default_rng(2))
    outcome = orchestrator.run_genesis(max_iterations=30)
    newness = [entry.raw[NEWNESS] for entry in passes(orchestrator)]
    assert not outcome.converged
    assert min(newness) > 0.5


def test_a_reasoner_that_repeats_itself_settles_and_not_on_its_first_low_pass():
    orchestrator = Orchestrator(reasoner=Repeating(settling=1.0), rng=np.random.default_rng(2))
    outcome = orchestrator.run_genesis(max_iterations=30)
    assert outcome.converged
    # Replayed pass by pass: the first low pass came earlier than the pass that settled.
    log, lows = DeltaLog(), []
    for entry in passes(orchestrator):
        log._entries.append(entry)
        lows.append(settled(log, config.CONVERGENCE_K_GENESIS).low)
    assert lows.index(True) + 1 < outcome.iterations


def test_both_sides_of_a_turn_are_measured_for_newness():
    orchestrator = Orchestrator(reasoner=StubReasoner(settling=0.6), rng=np.random.default_rng(2))
    orchestrator.take_turn("the gate was left open", 0.3)
    first = orchestrator.substrate.newness
    assert 1.0 < first <= 2.0                                  # her first sentence heard, her first reply
    orchestrator.take_turn("the gate was left open", 0.3)
    again = orchestrator.substrate.newness - first
    assert again < first                                       # the same sentence, heard again


def test_a_refused_thought_counts_no_newness():
    class Refusing(StubReasoner):
        def think(self, memory, coordinate):
            raise EmissionError("the model produced no text")

    orchestrator = Orchestrator(reasoner=Refusing(settling=0.6), rng=np.random.default_rng(2))
    outcome = orchestrator.run_genesis(max_iterations=3)
    assert outcome.refusals == 3 and orchestrator.substrate.newness == 0.0
