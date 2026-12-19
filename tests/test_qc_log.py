import json

import numpy as np
import pytest

from nyrel.qc.delta import StateDelta
from nyrel.qc.log import DeltaEntry, DeltaLog, StateTag
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import StubReasoner


def delta(magnitude=1.0):
    raw = np.full(13, magnitude / np.sqrt(13))
    return StateDelta(raw=raw, normalized=raw, magnitude=magnitude)


def test_every_entry_carries_a_timestamp_and_a_state_tag():
    # §18.1 makes both a design-stage prerequisite, not a convenience.
    log = DeltaLog()
    entry = log.record(delta(), StateTag.GENESIS_ITERATION)
    assert entry.tag is StateTag.GENESIS_ITERATION
    assert entry.timestamp > 0.0


def test_all_four_state_tags_exist():
    assert {tag.value for tag in StateTag} == {
        "genesis_iteration",
        "normal_turn",
        "silence_attempt",
        "idle_monologue",
    }


def test_entries_keep_the_raw_component_vector():
    # Calibration (§18) needs to re-normalise history; magnitudes alone cannot
    # be un-normalised after the fact.
    log = DeltaLog()
    entry = log.record(delta(2.0), StateTag.NORMAL_TURN)
    assert len(entry.raw) == 13
    assert np.linalg.norm(entry.raw) == pytest.approx(2.0)


def test_log_is_append_only_and_ordered():
    log = DeltaLog()
    for index in range(3):
        log.record(delta(float(index)), StateTag.NORMAL_TURN, timestamp=float(index))
    assert [entry.magnitude for entry in log.entries] == [0.0, 1.0, 2.0]
    assert len(log) == 3


def test_recent_returns_the_tail_oldest_first():
    log = DeltaLog()
    for index in range(5):
        log.record(delta(float(index)), StateTag.NORMAL_TURN)
    assert [entry.magnitude for entry in log.recent(2)] == [3.0, 4.0]
    # Asking for more than exists is not an error.
    assert len(log.recent(99)) == 5
    assert log.recent(0) == ()


def test_filtering_by_tag_separates_the_regimes():
    # What §18.8's investigation depends on being able to ask.
    log = DeltaLog()
    log.record(delta(9.0), StateTag.GENESIS_ITERATION)
    log.record(delta(1.0), StateTag.NORMAL_TURN)
    log.record(delta(8.0), StateTag.GENESIS_ITERATION)

    genesis = log.with_tag(StateTag.GENESIS_ITERATION)
    assert [entry.magnitude for entry in genesis] == [9.0, 8.0]
    assert len(log.with_tag(StateTag.IDLE_MONOLOGUE)) == 0


def test_roundtrip_through_jsonl(tmp_path):
    log = DeltaLog()
    log.record(delta(1.5), StateTag.SILENCE_ATTEMPT, timestamp=1000.0)
    log.record(delta(0.5), StateTag.IDLE_MONOLOGUE, timestamp=1001.0)

    path = tmp_path / "qc_delta_log.jsonl"
    log.save(path)
    loaded = DeltaLog.load(path)

    assert loaded.entries == log.entries


def test_saved_log_is_one_json_object_per_line(tmp_path):
    log = DeltaLog()
    log.record(delta(), StateTag.NORMAL_TURN)
    log.record(delta(), StateTag.NORMAL_TURN)
    path = tmp_path / "qc_delta_log.jsonl"
    log.save(path)
    assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 2


def test_loading_a_missing_log_yields_an_empty_one(tmp_path):
    assert len(DeltaLog.load(tmp_path / "absent.jsonl")) == 0


def test_saving_an_empty_log_roundtrips(tmp_path):
    path = tmp_path / "qc_delta_log.jsonl"
    DeltaLog().save(path)
    assert len(DeltaLog.load(path)) == 0


def test_entries_are_immutable():
    entry = DeltaEntry(1.0, StateTag.NORMAL_TURN, 1.0, (0.0,) * 13)
    with pytest.raises(AttributeError):
        entry.magnitude = 2.0


def test_close_turn_records_the_mean_and_never_fabricates_it(tmp_path):
    """The field added for the display, tested at the wiring rather than the type.

    §18.86's failure mode is a value that is computed and then not delivered,
    and the reason it survives review is that every natural test still passes:
    `DeltaEntry` accepts the field, the round-trip preserves whatever it is
    handed, and `None` is a valid value for it. Dropping
    `self_referentiality_mean=closing.self_referentiality_mean` from
    `_close_turn` breaks none of that. So this spies on the real `record`
    through a real `take_turn`, exactly as
    `test_idle_tick_wires_predictability_into_assess` does, and asserts on the
    argument delivered — the one thing a type or round-trip check cannot see.

    It also pins WHICH quantity arrives. The state vector carries the mean at
    index 12 and the substrate also holds a mass, and `raw` is the per-component
    CHANGE rather than the value, so three different numbers are within reach of
    a plausible mistake. Two of them are excluded by name below.
    """
    orchestrator = Orchestrator(reasoner=StubReasoner(), rng=np.random.default_rng(17))
    orchestrator.run_genesis(max_iterations=4)

    absent = object()
    real_record = orchestrator.log.record
    received = []

    def spy(delta, tag, **kwargs):
        received.append(kwargs.get("self_referentiality_mean", absent))
        return real_record(delta, tag, **kwargs)

    orchestrator.log.record = spy
    try:
        orchestrator.take_turn("a first probe utterance", 0.40)
        orchestrator.take_turn("a second probe utterance", 0.45)
    finally:
        orchestrator.log.record = real_record

    assert len(received) == 2, "each turn must close by recording a delta"
    assert absent not in received, (
        "_close_turn did not pass self_referentiality_mean through — the field "
        "exists and nothing populates it, which is exactly §18.86's shape"
    )

    closing = orchestrator.substrate.snapshot()
    entries = orchestrator.log.entries
    previous, last = entries[-2], entries[-1]

    # the value that arrived is the substrate's, and it is a mean
    assert last.self_referentiality_mean == pytest.approx(
        closing.self_referentiality_mean
    )
    assert 0.0 <= last.self_referentiality_mean <= 1.0

    # not the mass. The mass is a sum over items and leaves 0..1 as soon as
    # there are two of them, so this separates them rather than coinciding.
    assert len(orchestrator.substrate.items) > 1
    assert closing.self_referentiality_mass > 1.0
    assert last.self_referentiality_mean != pytest.approx(
        closing.self_referentiality_mass
    )

    # not raw[12] either. `raw` is `after.to_array() - before.to_array()`, so
    # index 12 is the CHANGE in the mean; the difference between two recorded
    # values reproduces it exactly, which is what makes them distinguishable.
    assert last.self_referentiality_mean - previous.self_referentiality_mean == (
        pytest.approx(last.raw[12])
    )
    assert last.self_referentiality_mean != pytest.approx(last.raw[12])

    # it survives the round trip
    path = tmp_path / "qc_delta_log.jsonl"
    orchestrator.log.save(path)
    reloaded = DeltaLog.load(path)
    assert [e.self_referentiality_mean for e in reloaded.entries] == pytest.approx(
        [e.self_referentiality_mean for e in entries]
    )

    # an entry recorded without it stays None, and is never coerced to 0.0.
    # 0.0 is the genuine empty-store reading — the mean of no items — so a
    # coerced absence would sit inside the range of real measurements and be
    # indistinguishable from one. The explicit zero below is what makes that
    # concrete: both survive, and they survive as different things.
    mixed = DeltaLog()
    mixed.record(delta(1.0), StateTag.NORMAL_TURN)
    mixed.record(delta(1.0), StateTag.NORMAL_TURN, self_referentiality_mean=0.0)
    mixed_path = tmp_path / "mixed.jsonl"
    mixed.save(mixed_path)
    back = DeltaLog.load(mixed_path).entries

    assert back[0].self_referentiality_mean is None
    assert back[1].self_referentiality_mean == 0.0
    assert back[1].self_referentiality_mean is not None

    # And the case the loader's default actually exists for: a log written
    # before the field did, which carries no such KEY. Recording None is not
    # that case — `save` writes an explicit null and `load` finds the key, so
    # the default never runs. Stripping the key is what reaches it.
    legacy_path = tmp_path / "legacy.jsonl"
    legacy = DeltaLog()
    legacy.record(delta(1.0), StateTag.NORMAL_TURN, self_referentiality_mean=0.5)
    legacy.save(legacy_path)
    stripped = []
    for line in legacy_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        del record["self_referentiality_mean"]
        stripped.append(json.dumps(record))
    legacy_path.write_text("\n".join(stripped) + "\n", encoding="utf-8")

    older = DeltaLog.load(legacy_path).entries
    assert len(older) == 1
    assert older[0].self_referentiality_mean is None, (
        "a log predating the field must load as None, not 0.0 — 0.0 is the "
        "empty-store reading and would be indistinguishable from a measurement"
    )
