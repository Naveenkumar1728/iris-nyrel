"""L5 (lead, 2026-10-14): her emotion state, QC log and reward state persist across restarts,
so a restart keeps her feeling and her history, not only her memories.

Pinned here:
* a restart restores everything she has earned — memory, both emotions, the consolidation
  accumulator, the reward cycle, the QC log and the scales deltas are measured against, the
  loudness scale, her temperament, the unread count — and re-derives what is derived
  (clusters, the match encoders' situational scales) by re-ingesting her memory;
* proof that nothing is lost or reset: the original and the restored instance, given the same
  next sentence, produce the same reply, the same emotion and the same delta;
* save → restore → save is the identity, across many restarts;
* a restart ends any conversation: she comes back in IDLE (or still in GENESIS, if genesis had
  not converged) and an outstanding prediction is discarded, as when a conversation ends in
  silence;
* old or partial saves are REFUSED with a reason, never loaded as a fresh start: an unknown
  format, a substrate-only file, another encoder's vectors, a missing file.
"""

import copy
import json

import numpy as np
import pytest

from nyrel.runtime.machine import State
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import StubReasoner
from nyrel.substrate import persistence as substrate_persistence

TEMPERAMENT = 0.1      # explicit, never a default: the production entry passes none
MOMENT = 0.05


def born(seed=3):
    orchestrator = Orchestrator(reasoner=StubReasoner(), rng=np.random.default_rng(seed),
                                temperament_scale=TEMPERAMENT, moment_scale=MOMENT)
    assert orchestrator.run_genesis(max_iterations=64).converged
    return orchestrator


def lived(seed=3):
    orchestrator = born(seed)
    orchestrator.take_turn("the kettle is on and the house is quiet", 0.08)
    orchestrator.take_turn("tell me what you were thinking about", 0.14)
    return orchestrator


def fell_silent(orchestrator):
    for _ in range(40):
        if orchestrator.escalate_silence():
            break
    assert orchestrator.state is State.IDLE
    orchestrator.idle_tick()
    orchestrator.idle_tick()
    return orchestrator


def restore(path, original, **overrides):
    """Restore with the original's reasoner and randomness, copied, so both can go on alike."""
    arguments = dict(reasoner=copy.deepcopy(original._reasoner), rng=copy.deepcopy(original._rng),
                     temperament_scale=TEMPERAMENT, moment_scale=MOMENT)
    arguments.update(overrides)
    return Orchestrator.restore(path, **arguments)


def clusters(instance):
    space = instance._space
    return sorted(sorted(space._item_ids[i] for i in cluster.member_indices)
                  for cluster in space.clusters)


def earned(orchestrator):
    """Everything a restart must keep, as plain data."""
    return {
        "substrate": substrate_persistence.to_dict(
            orchestrator.substrate, orchestrator._content_encoder.content_identity),
        "cycle": orchestrator.cycle.state_dict(),
        "consolidation": orchestrator.consolidation.state_dict(),
        "log": [(e.timestamp, e.tag, e.magnitude, e.raw, tuple(e.main_emotion.to_array()),
                 tuple(e.self_referential_emotion.to_array()), e.self_referentiality_mean,
                 e.measures_arrival) for e in orchestrator.log.entries],
        "meter": orchestrator._meter._scale.state_dict(),
        "reflex": orchestrator._reflex._scale.state_dict(),
        "temperament": None if orchestrator.temperament is None
        else tuple(orchestrator.temperament.to_array()),
        "unread": orchestrator.unread,
        "state": orchestrator.state,
        "conversational_scales": [s.state_dict() for s in orchestrator.conversational._encoder._scales],
        "monologue_scales": [s.state_dict() for s in orchestrator.monologue._encoder._scales],
        "conversational_clusters": clusters(orchestrator.conversational),
        "monologue_clusters": clusters(orchestrator.monologue),
    }


def without_clock(state):
    """`earned` minus wall-clock times: two instances taking the same turn a moment apart
    write different timestamps, which are infrastructure metadata, not her state (§10)."""
    state = copy.deepcopy(state)
    for item in state["substrate"]["items"]:
        item["timestamp"] = None
    state["log"] = [(None,) + entry[1:] for entry in state["log"]]
    return state


# ── nothing earned is lost ──────────────────────────────────────────────────

def test_a_restart_keeps_everything_she_has_earned(tmp_path):
    original = fell_silent(lived())
    path = tmp_path / "her_state.json"
    original.save(path)
    assert earned(restore(path, original)) == earned(original)


def test_after_a_restart_she_goes_on_exactly_as_she_would_have(tmp_path):
    original = fell_silent(lived())
    path = tmp_path / "her_state.json"
    original.save(path)
    restored = restore(path, original)
    a = original.take_turn("are you still there", 0.1)
    b = restored.take_turn("are you still there", 0.1)
    assert (a.response, a.applied.pad, a.magnitude) == (b.response, b.applied.pad, b.magnitude)
    assert without_clock(earned(restored)) == without_clock(earned(original))


def test_save_restore_save_is_the_identity_across_many_restarts(tmp_path):
    original = fell_silent(lived())
    path = tmp_path / "her_state.json"
    original.save(path)
    first = path.read_text(encoding="utf-8")
    current = original
    for _ in range(5):
        current = restore(path, current)
        current.save(path)
    assert path.read_text(encoding="utf-8") == first


def test_her_temperament_is_restored_not_drawn_again(tmp_path):
    original = fell_silent(lived())
    path = tmp_path / "her_state.json"
    original.save(path)
    restored = restore(path, original, rng=np.random.default_rng(999))
    assert restored.temperament == original.temperament


def test_her_emotion_is_restored_not_given_a_fresh_start(tmp_path):
    original = fell_silent(lived())
    path = tmp_path / "her_state.json"
    original.save(path)
    restored = restore(path, original, rng=np.random.default_rng(999))
    assert restored.substrate.main_emotion == original.substrate.main_emotion
    assert restored.substrate.self_referential_emotion == original.substrate.self_referential_emotion
    assert restored.consolidation.coordinate == original.consolidation.coordinate


# ── a restart ends a conversation ───────────────────────────────────────────

def test_a_restart_mid_conversation_ends_it_and_discards_the_outstanding_prediction(tmp_path):
    original = lived()
    assert original.state is State.ACTIVE and original.cycle.pending is not None
    path = tmp_path / "her_state.json"
    original.save(path)
    restored = restore(path, original)
    assert restored.state is State.IDLE
    assert restored.cycle.pending is None
    # The rest of the cycle is kept.
    kept = {k: v for k, v in original.cycle.state_dict().items() if k != "pending"}
    assert {k: v for k, v in restored.cycle.state_dict().items() if k != "pending"} == kept
    restored.take_turn("hello again", 0.1)                     # a new conversation begins


def test_a_restart_before_genesis_converged_returns_to_genesis(tmp_path):
    original = Orchestrator(reasoner=StubReasoner(settling=1.0), rng=np.random.default_rng(4),
                            temperament_scale=TEMPERAMENT, moment_scale=MOMENT)
    assert not original.run_genesis(max_iterations=3).converged
    path = tmp_path / "her_state.json"
    original.save(path)
    restored = restore(path, original)
    assert restored.state is State.GENESIS
    assert len(restored.log) == len(original.log) == 3
    restored.run_genesis(max_iterations=1)                     # genesis goes on from where it was
    assert len(restored.log) == 4


# ── old and partial saves are refused, never silently reset ─────────────────

def test_a_missing_file_is_refused_not_taken_as_a_new_life(tmp_path):
    with pytest.raises(FileNotFoundError):
        Orchestrator.restore(tmp_path / "nothing.json", reasoner=StubReasoner())


def test_an_unknown_format_is_refused(tmp_path):
    original = fell_silent(lived())
    path = tmp_path / "her_state.json"
    original.save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["format_version"] = 999
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="format"):
        restore(path, original)


def test_a_substrate_only_save_is_refused_with_what_is_missing(tmp_path):
    original = fell_silent(lived())
    path = tmp_path / "substrate.json"
    substrate_persistence.save(original.substrate, path,
                               encoder_identity=original._content_encoder.content_identity)
    with pytest.raises(ValueError, match="emotion state, QC log and reward state"):
        restore(path, original)


def test_a_save_missing_a_part_is_refused(tmp_path):
    original = fell_silent(lived())
    path = tmp_path / "her_state.json"
    original.save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["qc_log"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="qc_log"):
        restore(path, original)


def test_another_encoders_memory_is_refused(tmp_path):
    original = fell_silent(lived())
    path = tmp_path / "her_state.json"
    original.save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["substrate"]["content_encoder"] = "some/other/encoder"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(substrate_persistence.EncoderMismatch):
        restore(path, original)


def test_the_save_is_written_whole_or_not_at_all(tmp_path):
    original = fell_silent(lived())
    path = tmp_path / "her_state.json"
    original.save(path)
    assert path.exists() and not path.with_suffix(".json.tmp").exists()


# ── the running instance saves itself ───────────────────────────────────────

def test_the_worker_saves_after_every_completed_job_and_not_after_a_failed_one(tmp_path):
    from nyrel.runtime.worker import LLMWorker

    class Backend:
        aborts = False

        def clear_abort(self):
            pass

    path = tmp_path / "her_state.json"
    worker = LLMWorker(Orchestrator(reasoner=StubReasoner(), rng=np.random.default_rng(5)),
                       Backend(), state_path=path)
    def settled():
        worker.query(lambda _: None).result(timeout=60)    # the save runs after the result
        return path.read_text(encoding="utf-8")

    try:
        worker.run_genesis(max_iterations=64).result(timeout=60)
        saved = settled()
        with pytest.raises(ValueError):
            worker.escalate_silence().result(timeout=60)       # IDLE, not waiting: refused
        assert settled() == saved
        worker.take_turn("hello", 0.1).result(timeout=60)
        assert settled() != saved
        assert worker.save_failures == 0
    finally:
        worker.close(timeout=10)


def test_the_entry_point_restores_her_when_a_save_exists(tmp_path):
    import app
    from tests.test_entry import SteeringStandIn

    path = tmp_path / "her_state.json"
    original = lived()                      # the stand-in cannot generate, so she lives here
    original.save(path)
    worker, _ = app.build(backend=SteeringStandIn(), rng=np.random.default_rng(7), state_path=path)
    try:
        after = worker.query(earned).result(timeout=60)
    finally:
        worker.close(timeout=10)
    before = earned(original)
    assert after["state"] is State.IDLE
    for key in ("substrate", "consolidation", "log", "meter", "reflex", "temperament",
                "conversational_clusters", "monologue_clusters"):
        assert after[key] == before[key], key


def test_the_entry_point_starts_a_first_life_when_there_is_no_save_yet(tmp_path):
    import app
    from tests.test_entry import SteeringStandIn

    worker, _ = app.build(backend=SteeringStandIn(), rng=np.random.default_rng(8),
                          state_path=tmp_path / "her_state.json")
    try:
        assert worker.query(lambda o: (o.state, len(o.substrate))).result(timeout=60) == (State.GENESIS, 0)
    finally:
        worker.close(timeout=10)


# ── saving is ON BY DEFAULT (ruling of 2026-10-15) ──────────────────────────
# "A forgotten setting can never lose her life": the single production entry point saves to
# the standard path unless a caller explicitly opts out with `state_path=None`. Every test runs
# with the standard path redirected to its own tmp file (`conftest.py`).

def test_tests_never_touch_her_real_state():
    from nyrel import config

    assert config.HER_STATE_PATH != config.DATA_DIR / "her_state.json"


def test_saving_is_on_by_default_at_the_standard_path():
    import app
    from nyrel import config
    from tests.test_entry import SteeringStandIn

    original = lived()
    original.save(config.HER_STATE_PATH)
    worker, _ = app.build(backend=SteeringStandIn(), rng=np.random.default_rng(9))
    try:
        assert worker._state_path == config.HER_STATE_PATH            # it will save there
        restored = worker.query(lambda o: (o.state, len(o.substrate))).result(timeout=60)
    finally:
        worker.close(timeout=10)
    assert restored == (State.IDLE, len(original.substrate))          # and restored from there


def test_opting_out_is_explicit_and_persists_nothing():
    import app
    from nyrel import config
    from tests.test_entry import SteeringStandIn

    lived().save(config.HER_STATE_PATH)
    worker, _ = app.build(backend=SteeringStandIn(), rng=np.random.default_rng(10), state_path=None)
    try:
        assert worker._state_path is None
        assert worker.query(lambda o: (o.state, len(o.substrate))).result(timeout=60) == (State.GENESIS, 0)
    finally:
        worker.close(timeout=10)
