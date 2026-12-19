"""7DS watches and reports only — no pull — until the lead switches it on (ruling S5, 2026-10-20).

And its limits are never set by her own behaviour (S2): the 58 max-of-healthy ceilings measured
on 2026-10-19 are withdrawn from config; the measurement stays as a record.

Pinned:
* production's pull is OFF;
* with the pull off, what surfaces for every thought is exactly what surfaces with 7DS absent —
  even when its reading is at full strength;
* it still reads every channel after every step in every mode, and logs each reading;
* config holds no ceiling taken from her lives.
"""

import json
import logging
from pathlib import Path

import numpy as np

from nyrel import config
from nyrel.emotion.pad import PADCoordinate
from nyrel.qc.log import StateTag
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import StubReasoner
from nyrel.safety.drift import DriftReading
from nyrel.safety.sevendes import CHANNELS, RegulationState

MEASURED = Path(__file__).resolve().parents[1] / "artifacts" / "memory_2026_10" / "s7ds_ceilings.json"


def test_the_pull_is_off_in_production():
    assert config.SEVENDS_PULL is False


def test_no_ceiling_taken_from_her_lives_is_in_config():
    for table in (config.SEVENDS_SWING_CEILINGS, config.SEVENDS_INTENSITY_CEILINGS,
                  config.SEVENDS_REINFORCEMENT_CEILINGS, config.SEVENDS_LAYER1_CEILINGS):
        assert table == {}


FULL = RegulationState(
    drift=DriftReading(persistence=1.0, breadth=0.0, direction=PADCoordinate(1.0, 0.0, 0.0),
                       path_length=1.0, samples=32),
    collapse=1.0, ceiling_exceeded=True, ceiling_pressure=1.0, bias_strength=1.0)


def _life(at_full_strength):
    """One stub life through genesis, two turns, silence and idle; what surfaced for each thought."""
    her = Orchestrator(reasoner=StubReasoner(settling=0.6), rng=np.random.default_rng(11))
    if at_full_strength:
        her._guard.assess = lambda log: FULL           # 7DS reading full strength after every step
    else:
        her._guard.retrieval_bias = lambda state, items, relevance=None: list(zip(items, relevance))
    surfaced = []
    real = her._surface

    def spy(scores):
        chosen = real(scores)
        surfaced.append((her.state.value, [item.content for item in chosen]))
        return chosen

    her._surface = spy
    assert her.run_genesis(max_iterations=64).converged
    her.take_turn("a first sentence, about rain", 0.1)
    her.take_turn("a second sentence, about the sea", 0.1)
    for _ in range(40):
        if her.escalate_silence():
            break
    for _ in range(5):
        her.idle_tick()
    return surfaced


def test_with_the_pull_off_what_surfaces_is_exactly_what_surfaces_with_7ds_absent():
    absent = _life(at_full_strength=False)
    full = _life(at_full_strength=True)
    assert {kind for kind, _ in absent} >= {"genesis", "silence_waiting", "idle"}
    assert full == absent


def test_with_the_pull_on_a_full_strength_reading_does_change_what_surfaces(monkeypatch):
    # The control: the comparison above can fail, so its passing means something.
    monkeypatch.setattr(config, "SEVENDS_PULL", True)
    assert _life(at_full_strength=True) != _life(at_full_strength=False)


def test_every_reading_is_still_taken_and_logged_after_every_step_in_every_mode(caplog):
    her = Orchestrator(reasoner=StubReasoner(settling=0.6), rng=np.random.default_rng(9))
    with caplog.at_level(logging.INFO, logger="nyrel.sevends"):
        assert her.run_genesis(max_iterations=64).converged
        her.take_turn("a sentence", 0.1)
        for _ in range(40):
            if her.escalate_silence():
                break
        her.idle_tick()
    readings = [r for r in caplog.records if r.name == "nyrel.sevends"]
    assert len(readings) == len(her.log)                      # one per logged step
    assert {entry.tag for entry in her.log.entries} == {
        StateTag.GENESIS_ITERATION, StateTag.NORMAL_TURN, StateTag.SILENCE_ATTEMPT, StateTag.IDLE_MONOLOGUE}
    for record in readings:
        assert all(f"{name}(" in record.getMessage() for name in CHANNELS)
    assert her.last_regulation is not None and len(her.last_regulation.channels) == len(CHANNELS)


def test_the_monitoring_view_shows_the_switch_and_raw_readings_not_zeros_by_construction():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from viz.server import Observer

    her = Orchestrator(reasoner=StubReasoner(settling=0.6), rng=np.random.default_rng(9))
    assert her.run_genesis(max_iterations=64).converged
    shown = Observer(her).snapshot()["sevends"]
    assert shown["pull"] is False
    assert set(shown["channels"]) == set(CHANNELS)
    assert "bias_strength" not in shown and "ceiling_pressure" not in shown
