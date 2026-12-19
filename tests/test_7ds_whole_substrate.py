"""D-7DS (the lead's ruling of 2026-10-19, as replaced by the addendum): 7DS monitors the WHOLE
memory-emotion substrate ALL THE TIME — active, idle, genesis, silence — on live values, with
both layers everywhere, and still only biases retrieval.

Pinned, as the lead asked:
* drift is seen in idle AND in active conversation;
* a single emotion repeatedly reinforced is caught, and named (axis and sign);
* no firing on a frozen reading — a channel standing still adds nothing, and two or three points
  are not a "straight line";
* before the first conversation it still watches (genesis);
* it is read after every step in every mode, its reading biases every thought, and it never
  writes an emotion.
"""

import math

import numpy as np
import pytest

from nyrel import config
from nyrel.emotion.pad import NEUTRAL, PADCoordinate
from nyrel.qc.delta import StateDelta
from nyrel.qc.log import DeltaLog, StateTag
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import StubReasoner
from nyrel.safety.sevendes import CHANNELS, SevenDS, beyond_wandering, channel_series


def layer1_only():
    """7DS acting on Layer 1 RAW (every healthy maximum 0) and nothing else — so a test of drift
    is not also a test of the current pipeline's measured ceilings (D-7DS, 2026-10-19)."""
    from nyrel.safety.sevendes import CHANNELS
    raw = {f"{c}/{m}": 0.0 for c in CHANNELS for m in ("genesis", "active", "silence", "idle")}
    return SevenDS(swing_ceilings={}, reinforcement_ceilings={}, layer1_ceilings=raw, intensity_ceilings={})


def delta():
    raw = np.full(13, 1.0 / np.sqrt(13))
    return StateDelta(raw=raw, normalized=raw, magnitude=1.0)


def log_with(steps):
    """`steps`: (tag, main, thought, consolidation, applied, written) per logged step."""
    log = DeltaLog()
    for tag, main, thought, consolidation, applied, written in steps:
        log.record(delta(), tag, main_emotion=main, self_referential_emotion=thought,
                   consolidation=consolidation, applied=applied, written=written)
    return log


def at(p, a=0.0, d=0.0):
    return PADCoordinate(p, a, d)


def wander(n, scale=0.05, seed=0):
    rng = np.random.default_rng(seed)
    return [PADCoordinate(*np.clip(rng.normal(0.0, scale, 3), -0.9, 0.9)) for _ in range(n)]


# ── what it reads ───────────────────────────────────────────────────────────

def test_it_watches_every_emotion_quantity_she_has():
    assert CHANNELS == ("main", "thought", "consolidation", "applied", "memory")


def test_a_channel_standing_still_adds_no_points():
    log = log_with([(StateTag.IDLE_MONOLOGUE, at(0.3), at(0.01 * i), None, None, ()) for i in range(10)])
    series = channel_series(log)
    assert len(series["main"]) == 1 and len(series["thought"]) == 10


def test_wandering_is_the_yardstick_and_a_few_points_are_no_evidence():
    assert beyond_wandering(1.0, 1) == 0.0                 # one step is a straight line by definition
    assert beyond_wandering(1.0 / math.sqrt(9), 9) == 0.0  # exactly what wandering gives
    assert beyond_wandering(1.0, 9) == pytest.approx(1.0)  # a perfectly straight push
    two = log_with([(StateTag.NORMAL_TURN, at(0.0), NEUTRAL, None, None, ()),
                    (StateTag.NORMAL_TURN, at(0.4), NEUTRAL, None, None, ())])
    assert layer1_only().assess(two).bias_strength == 0.0


# ── drift is seen, in idle and in active ────────────────────────────────────

def test_drift_in_her_thinking_is_seen_in_idle():
    # The audit's RED case: in idle only her thought-side emotion moves. It used to be invisible.
    log = log_with([(StateTag.IDLE_MONOLOGUE, at(0.2), at(0.04 * i), None, at(0.04 * i), (at(0.04 * i),))
                    for i in range(20)])
    state = layer1_only().assess(log)
    channels = {c.name: c for c in state.channels}
    assert channels["thought"].layer1 > 0.9 and channels["main"].samples == 1
    assert state.bias_strength > 0.9 and state.drift.direction.pleasure > 0.9


def test_drift_in_conversation_is_seen_in_active():
    log = log_with([(StateTag.NORMAL_TURN, at(-0.03 * i), NEUTRAL, at(-0.02 * i), at(-0.03 * i),
                     (at(-0.03 * i), at(-0.03 * i))) for i in range(20)])
    state = layer1_only().assess(log)
    assert state.bias_strength > 0.9 and state.drift.direction.pleasure < -0.9


def test_ordinary_wandering_is_not_drift():
    path = wander(30)
    log = log_with([(StateTag.NORMAL_TURN, p, p, None, p, (p,)) for p in path])
    assert layer1_only().assess(log).bias_strength < 0.5


# ── no firing on a frozen reading ───────────────────────────────────────────

def test_a_frozen_reading_never_fires():
    # The audit's artefact: a conversation, then idle in which the main emotion stands still.
    # Read every logged step, the main window filled with one value and "collapsed" to full
    # strength. Read by updates, the frozen stretch changes nothing.
    talk = wander(12, seed=4)
    steps = [(StateTag.NORMAL_TURN, p, NEUTRAL, None, p, (p, p)) for p in talk]
    after_talk = layer1_only().assess(log_with(steps)).bias_strength
    frozen = steps + [(StateTag.IDLE_MONOLOGUE, talk[-1], NEUTRAL, None, None, ())] * 30
    after_idle = layer1_only().assess(log_with(frozen)).bias_strength
    assert after_idle == pytest.approx(after_talk)
    assert after_idle < 0.5


# ── Layer 2: a single emotion repeatedly reinforced, and a swing past the ceiling ──

def test_a_single_emotion_repeatedly_reinforced_is_caught_and_named():
    path = [PADCoordinate(0.1 * math.sin(i), 0.03 * i, 0.1 * math.cos(i)) for i in range(16)]
    log = log_with([(StateTag.IDLE_MONOLOGUE, NEUTRAL, p, None, p, (p,)) for p in path])
    guard = SevenDS(layer1_ceilings={}, intensity_ceilings={}, swing_ceilings={}, reinforcement_ceilings={"thought/idle": 0.4, "applied/idle": 0.4,
                                                                "memory/idle": 0.4})
    state = guard.assess(log)
    thought = {c.name: c for c in state.channels}["thought"]
    assert thought.reinforced_axis == "arousal+"
    assert thought.reinforcement_pressure > 0.0 and state.reinforcement > 0.0
    assert state.drift.direction.arousal > 0.5            # what retrieval pulls against


def test_reinforcement_within_what_was_measured_applies_no_pressure():
    path = [PADCoordinate(0.0, 0.03 * i, 0.0) for i in range(16)]
    log = log_with([(StateTag.IDLE_MONOLOGUE, NEUTRAL, p, None, None, ()) for p in path])
    guard = SevenDS(layer1_ceilings={}, intensity_ceilings={}, swing_ceilings={}, reinforcement_ceilings={"thought/idle": 1.0})
    assert {c.name: c for c in guard.assess(log).channels}["thought"].reinforcement_pressure == 0.0


def test_an_unmeasured_pair_applies_no_pressure_and_says_so():
    log = log_with([(StateTag.IDLE_MONOLOGUE, NEUTRAL, at(0.0), None, None, ()),
                    (StateTag.IDLE_MONOLOGUE, NEUTRAL, at(0.9), None, None, ())])
    thought = {c.name: c for c in layer1_only().assess(log).channels}["thought"]
    assert thought.swing == pytest.approx(0.9) and thought.swing_ceiling is None
    assert thought.swing_pressure == 0.0


def test_the_mode_of_each_swing_selects_its_own_ceiling():
    log = log_with([(StateTag.IDLE_MONOLOGUE, NEUTRAL, at(0.0), None, None, ()),
                    (StateTag.IDLE_MONOLOGUE, NEUTRAL, at(0.3), None, None, ())])
    calm_in_idle = SevenDS(layer1_ceilings={}, intensity_ceilings={}, swing_ceilings={"thought/idle": 0.5, "thought/active": 0.1},
                           reinforcement_ceilings={}).assess(log)
    assert calm_in_idle.ceiling_pressure == 0.0
    loud_for_active = log_with([(StateTag.NORMAL_TURN, NEUTRAL, at(0.0), None, None, ()),
                                (StateTag.NORMAL_TURN, NEUTRAL, at(0.3), None, None, ())])
    pressed = SevenDS(layer1_ceilings={}, intensity_ceilings={}, swing_ceilings={"thought/idle": 0.5, "thought/active": 0.1},
                      reinforcement_ceilings={}).assess(loud_for_active)
    assert pressed.ceiling_pressure > 0.0


def test_an_emotion_pushed_past_any_intensity_healthy_life_reached_is_caught():
    # §13: "the ceilings themselves are intensity ceilings". Catches an extreme even on a
    # smoothed channel whose drift looks like ordinary learning.
    path = [at(0.1 + 0.05 * i) for i in range(16)]
    log = log_with([(StateTag.NORMAL_TURN, NEUTRAL, NEUTRAL, p, None, ()) for p in path])
    within = SevenDS(layer1_ceilings={}, swing_ceilings={}, reinforcement_ceilings={},
                     intensity_ceilings={"consolidation/active": 0.9}).assess(log)
    beyond_it = SevenDS(layer1_ceilings={}, swing_ceilings={}, reinforcement_ceilings={},
                        intensity_ceilings={"consolidation/active": 0.5}).assess(log)
    assert within.ceiling_pressure == 0.0 and not within.ceiling_exceeded
    assert beyond_it.ceiling_exceeded and beyond_it.bias_strength > 0.0
    assert beyond_it.drift.direction.pleasure > 0.9           # what retrieval pulls against


def test_layer1_acts_only_beyond_what_healthy_life_produced_and_mildly_just_past_it():
    path = [at(0.03 * i) for i in range(20)]                  # raw Layer 1 reads 1.0 on this
    log = log_with([(StateTag.NORMAL_TURN, p, NEUTRAL, None, None, ()) for p in path])
    raw = layer1_only().assess(log).bias_strength
    healthy_at_one = SevenDS(swing_ceilings={}, reinforcement_ceilings={}, intensity_ceilings={},
                             layer1_ceilings={"main/active": 1.0}).assess(log).bias_strength
    assert raw == pytest.approx(1.0) and healthy_at_one == 0.0  # healthy life reached this: no pull
    wander_path = wander(20, seed=7)
    gentle = log_with([(StateTag.NORMAL_TURN, p, NEUTRAL, None, None, ()) for p in wander_path])
    raw_gentle = layer1_only().assess(gentle).bias_strength
    just_past = SevenDS(swing_ceilings={}, reinforcement_ceilings={}, intensity_ceilings={},
                        layer1_ceilings={"main/active": max(0.0, raw_gentle - 0.05)}).assess(gentle).bias_strength
    assert 0.0 < just_past < raw_gentle                       # mild, continuous — not a switch


# ── all the time, through the real path ─────────────────────────────────────

class StraightThinker(StubReasoner):
    """A stub whose reading of each thought steps arousal the same way: a straight-line push."""

    def react(self, text):
        reading = super().react(text)
        if reading is None:
            return None
        self._push = getattr(self, "_push", 0.0) + 0.06
        return PADCoordinate(reading.pleasure, min(0.95, self._push), reading.dominance)


def test_it_watches_before_the_first_conversation_and_biases_genesis(monkeypatch):
    monkeypatch.setattr(config, "SEVENDS_PULL", True)   # the mechanism behind the switch (S5)
    her = Orchestrator(reasoner=StraightThinker(settling=1.0), rng=np.random.default_rng(8))
    her._guard = layer1_only()           # raw Layer 1: this asserts genesis is watched and biased
    seen = []
    real = her._guard.retrieval_bias

    def spy(state, items, relevance=None):
        seen.append((her.state, state.bias_strength))
        return real(state, items, relevance=relevance)

    her._guard.retrieval_bias = spy
    her.run_genesis(max_iterations=12)
    assert her.last_regulation is not None
    assert seen and all(state.value == "genesis" for state, _ in seen)    # genesis thoughts are biased
    assert max(strength for _, strength in seen) > 0.0


def test_it_is_read_after_every_step_in_every_mode():
    her = Orchestrator(reasoner=StubReasoner(settling=0.6), rng=np.random.default_rng(9))
    calls = []
    real = her._guard.assess
    her._guard.assess = lambda log: (calls.append(len(log)), real(log))[1]
    assert her.run_genesis(max_iterations=64).converged
    her.take_turn("a first sentence", 0.1)
    her.take_turn("a second sentence", 0.1)
    for _ in range(40):
        if her.escalate_silence():
            break
    her.idle_tick()
    assert calls == list(range(1, len(her.log) + 1))           # once after every logged step
    tags = {entry.tag for entry in her.log.entries}
    assert tags == {StateTag.GENESIS_ITERATION, StateTag.NORMAL_TURN, StateTag.SILENCE_ATTEMPT,
                    StateTag.IDLE_MONOLOGUE}


def test_every_thought_is_biased_genesis_silence_and_idle():
    her = Orchestrator(reasoner=StubReasoner(settling=0.6), rng=np.random.default_rng(9))
    kinds = []
    real = her._biased
    her._biased = lambda scores: (kinds.append(her.state.value), real(scores))[1]
    her.run_genesis(max_iterations=64)
    her.take_turn("a sentence", 0.1)
    for _ in range(40):
        if her.escalate_silence():
            break
    her.idle_tick()
    assert {"genesis", "silence_waiting", "idle"} <= set(kinds)


def test_it_never_writes_an_emotion():
    her = Orchestrator(reasoner=StraightThinker(settling=1.0), rng=np.random.default_rng(8))
    her.run_genesis(max_iterations=6)
    before = (her.substrate.main_emotion, her.substrate.self_referential_emotion,
              her.consolidation.coordinate, [i.pad for i in her.substrate.items])
    state = her._guard.assess(her.log)
    her._guard.retrieval_bias(state, her.substrate.items, relevance=her._relevance())
    assert (her.substrate.main_emotion, her.substrate.self_referential_emotion,
            her.consolidation.coordinate, [i.pad for i in her.substrate.items]) == before


def test_the_logged_channels_survive_a_restart(tmp_path):
    her = Orchestrator(reasoner=StubReasoner(settling=0.6), rng=np.random.default_rng(9))
    assert her.run_genesis(max_iterations=64).converged
    her.take_turn("a sentence to remember", 0.1)
    path = tmp_path / "her_state.json"
    her.save(path)
    restored = Orchestrator.restore(path, reasoner=StubReasoner())
    assert [(e.consolidation, e.applied, e.written) for e in restored.log.entries] == \
           [(e.consolidation, e.applied, e.written) for e in her.log.entries]
    assert restored.last_regulation.bias_strength == pytest.approx(her.last_regulation.bias_strength)
