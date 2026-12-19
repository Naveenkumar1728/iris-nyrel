"""D6: a thought is given RELEVANT memories down to a measured noise floor — no count. No model.

Replaces the hand-set six (`retrieved[-6:]`). Pinned here: relevance is similarity to what was
last on her mind; the floor is the measured one and its derivation still says what the config
says; nothing in the path counts; 7DS and silence pressure bias from relevance, and 7DS can
still surface counterbalancing material that resembles nothing she was just thinking.
"""

import json
import math
import pathlib

import numpy as np
import pytest

from nyrel import config
from nyrel.eal.encoding import ESVCEncoder, HashingContentEncoder
from nyrel.emotion.pad import NEUTRAL, PADCoordinate
from nyrel.qc.delta import StateDelta
from nyrel.qc.log import DeltaLog, StateTag
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import StubReasoner
from nyrel.safety.sevendes import SevenDS
from nyrel.substrate.items import Origin
from nyrel.substrate.relevance import (
    above_floor, content_kernel, relevance_to_newest, signature_kernel)
from nyrel.substrate.store import Substrate

REPO = pathlib.Path(__file__).resolve().parent.parent
ENCODER = ESVCEncoder()
ORTHOGONAL = math.exp(-1.0 / config.EAL_DBSCAN_EPS)      # the kernel of sharing nothing


def layer1_only():
    """7DS acting on Layer 1 RAW (every healthy maximum 0) and nothing else — so a test of drift
    is not also a test of the current pipeline's measured ceilings (D-7DS, 2026-10-19)."""
    from nyrel.safety.sevendes import CHANNELS
    raw = {f"{c}/{m}": 0.0 for c in CHANNELS for m in ("genesis", "active", "silence", "idle")}
    return SevenDS(swing_ceilings={}, reinforcement_ceilings={}, layer1_ceilings=raw, intensity_ceilings={})


def store(*rows):
    """rows: (text, pad, weight, origin)."""
    substrate = Substrate()
    for index, (text, pad, weight, origin) in enumerate(rows):
        substrate.write(text, pad, weight, origin, None if origin.hers else 0.3,
                        content_vector=ENCODER.sparse_content(text),
                        self_reference=0.2 + 0.05 * index,
                        reaction=PADCoordinate(0.1 * index, -0.2, 0.15))
    return substrate


CALM = PADCoordinate(0.2, -0.1, 0.1)


# ── relevance ───────────────────────────────────────────────────────────────

def test_an_empty_store_has_no_cue_and_surfaces_nothing():
    assert relevance_to_newest(()) == []
    assert above_floor((), []) == []


def test_relevance_is_similarity_to_the_newest_memory():
    substrate = store(
        ("violins have four strings", CALM, 0.4, Origin.LEAD),
        ("the kettle is on the stove again", CALM, 0.4, Origin.LEAD),
        ("the kettle is on the stove", CALM, 0.4, Origin.LEAD),
    )
    unrelated, related, newest = relevance_to_newest(substrate.items)
    assert newest == pytest.approx(1.0)
    assert unrelated == pytest.approx(signature_kernel(substrate.items[0], substrate.items[2]))
    assert unrelated < config.RELEVANCE_NOISE_FLOOR < related < newest


def test_relevance_is_by_meaning_and_by_feeling():
    """D1: the same words felt oppositely are less alike than the same words felt the same,
    and a memory with no reading is compared on its content alone."""
    def one(text, reaction):
        substrate = Substrate()
        substrate.write(text, CALM, 0.4, Origin.LEAD, 0.3,
                        content_vector=ENCODER.sparse_content(text),
                        self_reference=0.31, reaction=reaction)
        return substrate.items[0]

    glad = PADCoordinate(0.8, 0.1, 0.2)
    same = signature_kernel(one("the door was open", glad), one("the door was open", glad * 0.5))
    opposed = signature_kernel(one("the door was open", glad), one("the door was open", glad * -1.0))
    unread = signature_kernel(one("the door was open", glad), one("the door was open", None))
    assert same == pytest.approx(1.0)                    # direction, not size
    assert opposed == pytest.approx(ORTHOGONAL)          # content +1, feeling -1: nothing left
    assert unread == pytest.approx(1.0)                  # no reading: content stands alone
    assert opposed < config.RELEVANCE_NOISE_FLOOR < same


def test_the_kernel_is_the_falloff_matching_already_uses():
    a = ENCODER.sparse_content("the kettle is on the stove")
    assert content_kernel(a, a) == pytest.approx(1.0)
    assert content_kernel(a, ENCODER.sparse_content("violins")) == pytest.approx(ORTHOGONAL)
    assert content_kernel(a, ()) == pytest.approx(ORTHOGONAL)       # no content: like nothing


# ── the floor ───────────────────────────────────────────────────────────────

def test_only_items_above_the_floor_surface_least_relevant_first():
    substrate = store(*[(f"w{i}", CALM, 0.4, Origin.LEAD) for i in range(5)])
    scores = [0.9, 0.1, 0.5, config.RELEVANCE_NOISE_FLOOR, 0.45]
    assert [item.content for item in above_floor(substrate.items, scores)] == ["w4", "w2", "w0"]


def test_equal_scores_keep_the_order_they_were_written_in():
    substrate = store(*[(f"w{i}", CALM, 0.4, Origin.LEAD) for i in range(4)])
    assert [i.content for i in above_floor(substrate.items, [0.7, 0.5, 0.7, 0.5])] == [
        "w1", "w3", "w0", "w2"]


def test_scores_and_items_must_correspond():
    substrate = store(("w0", CALM, 0.4, Origin.LEAD))
    with pytest.raises(ValueError, match="1 items but 2 scores"):
        above_floor(substrate.items, [0.5, 0.5])




def test_an_encoder_with_no_measured_floor_is_refused():
    class Unmeasured:
        identity = "some/other/encoder"
        dimensions = 8

        def encode(self, text):
            return np.zeros(8)

    with pytest.raises(ValueError, match="no relevance noise floor has been measured"):
        Orchestrator(reasoner=StubReasoner(), rng=np.random.default_rng(1),
                     content_encoder=Unmeasured())


def test_no_count_remains():
    assert not hasattr(config, "THOUGHT_SURFACED_ITEMS")
    import inspect
    from nyrel.runtime import orchestrator
    assert "[-6:]" not in inspect.getsource(orchestrator)


# ── through the orchestrator ────────────────────────────────────────────────

class Recording(StubReasoner):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.thoughts: list[tuple[str, ...]] = []

    def think(self, memory, coordinate):
        self.thoughts.append(tuple(turn.text for turn in memory))
        return super().think(memory, coordinate)


def test_the_first_thought_is_given_nothing_and_the_second_its_predecessor():
    reasoner = Recording(settling=0.6)
    orchestrator = Orchestrator(reasoner=reasoner, rng=np.random.default_rng(2))
    orchestrator.run_genesis(max_iterations=3)
    assert reasoner.thoughts[0] == ()
    assert reasoner.thoughts[1] == (orchestrator.substrate.items[0].content,)


def test_a_thought_is_given_more_than_six_memories_when_more_than_six_are_relevant():
    reasoner = Recording(settling=0.6)
    orchestrator = Orchestrator(reasoner=reasoner, rng=np.random.default_rng(2))
    # 7DS held out: this tests D6's floor alone. 7DS now biases every thought (D-7DS);
    # its effect on surfacing is tested in test_safety.py.
    orchestrator._biased = lambda scores: scores
    for index in range(9):
        orchestrator.take_turn(f"the kettle is on the stove again and again {index}", 0.3)
    orchestrator.escalate_silence()
    assert len(reasoner.thoughts[-1]) > 6


def test_a_thought_is_not_given_what_resembles_nothing_she_was_just_thinking():
    reasoner = Recording(settling=0.6)
    orchestrator = Orchestrator(reasoner=reasoner, rng=np.random.default_rng(2))
    # 7DS held out: this tests D6's floor alone. 7DS now biases every thought (D-7DS);
    # its effect on surfacing is tested in test_safety.py.
    orchestrator._biased = lambda scores: scores
    orchestrator.take_turn("violins have four strings", 0.3)
    orchestrator.take_turn("the kettle is on the stove", 0.3)
    orchestrator.take_turn("the kettle is on the stove again", 0.3)
    # Zero pressure: escalation's bias vanishes and what surfaces is relevance alone.
    orchestrator._silence_pressure = lambda: 0.0
    orchestrator.escalate_silence()

    given = reasoner.thoughts[-1]
    assert given, "something must surface for this to mean anything"
    assert given[-1] == orchestrator.substrate.items[-2].content      # the cue itself, last
    assert any("kettle" in text for text in given)
    assert not any("violins" in text for text in given)


# ── biases start from relevance ─────────────────────────────────────────────

def delta(magnitude=1.0):
    raw = np.full(13, magnitude / np.sqrt(13))
    return StateDelta(raw=raw, normalized=raw, magnitude=magnitude)


def log_of(path):
    log = DeltaLog()
    for point in path:
        log.record(delta(), StateTag.NORMAL_TURN, main_emotion=point,
                   self_referential_emotion=NEUTRAL)
    return log


def drifting_store():
    return store(
        ("an old remark from outside", PADCoordinate(-0.8, 0.0, 0.0), 0.05, Origin.LEAD),
        ("the thing she keeps going over", PADCoordinate(0.8, 0.0, 0.0), 0.9, Origin.EAL_MONOLOGUE),
        ("the thing she keeps going over again", PADCoordinate(0.8, 0.0, 0.0), 0.9, Origin.EAL_MONOLOGUE),
    )


def test_with_no_drift_the_biased_scores_are_exactly_relevance():
    substrate = drifting_store()
    relevance = relevance_to_newest(substrate.items)
    guard = layer1_only()
    state = guard.assess(log_of([NEUTRAL] * 8))
    assert state.bias_strength == 0.0
    scores = [score for _, score in guard.retrieval_bias(state, substrate.items, relevance=relevance)]
    assert scores == pytest.approx(relevance)
    assert [i.content for i in above_floor(substrate.items, scores)] == [
        "the thing she keeps going over", "the thing she keeps going over again"]


def test_under_drift_counterbalancing_material_surfaces_though_it_resembles_nothing():
    """§13's lever survives D6. The old remark shares no word with what she is ruminating on,
    so relevance alone leaves it below the floor; under drift toward pleasure it is opposed and
    external, and the bias lifts it above."""
    substrate = drifting_store()
    relevance = relevance_to_newest(substrate.items)
    assert relevance[0] < config.RELEVANCE_NOISE_FLOOR

    guard = layer1_only()
    state = guard.assess(log_of([PADCoordinate(step * 0.09, 0.0, 0.0) for step in range(12)]))
    assert state.bias_strength > 0.9
    scores = [score for _, score in guard.retrieval_bias(state, substrate.items, relevance=relevance)]
    given = [item.content for item in above_floor(substrate.items, scores)]
    assert given[-1] == "an old remark from outside"          # and it is the highest-scored


def test_the_bias_arrives_continuously_from_relevance():
    substrate = drifting_store()
    relevance = relevance_to_newest(substrate.items)
    import dataclasses

    guard = layer1_only()
    drifting = guard.assess(log_of([PADCoordinate(step * 0.09, 0.0, 0.0) for step in range(12)]))
    curve = []
    for strength in np.linspace(0.0, 1.0, 21):
        state = dataclasses.replace(drifting, bias_strength=float(strength))
        curve.append(guard.retrieval_bias(state, substrate.items, relevance=relevance)[0][1])
    assert curve[0] == pytest.approx(relevance[0])                 # no drift: relevance, exactly
    assert curve == sorted(curve)                                  # rising toward the counterweight
    assert max(b - a for a, b in zip(curve, curve[1:])) < 0.06     # in even steps, no jump


def test_omitting_relevance_keeps_the_uniform_base():
    substrate = drifting_store()
    guard = layer1_only()
    state = guard.assess(log_of([NEUTRAL] * 8))
    assert [s for _, s in guard.retrieval_bias(state, substrate.items)] == pytest.approx([1.0] * 3)
    with pytest.raises(ValueError, match="3 items but 2 relevance"):
        guard.retrieval_bias(state, substrate.items, relevance=[0.5, 0.5])
