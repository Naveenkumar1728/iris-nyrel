"""E1–E3 (planning session, 2026-10-19; none shapes her): her life survives power loss, a failed
save is loud, and a non-finite value can never enter her or her save.

* E1 — a save goes temp file → flush + fsync → atomic replace, and the previous save is kept
  as a backup; if the main save cannot be read, she is restored from the backup and that is
  REPORTED (logged, printed, and on the instance), never silent.
* E2 — a save that fails is printed and logged with its reason, not only counted.
* E3 — a non-finite loudness is refused at the seam, before anything about her moves (the
  audit reproduced one NaN refusing every later turn and being saved); a non-finite value is
  refused by the save itself, and a save holding one is unreadable.
"""

import json
import logging
import math
import os

import numpy as np
import pytest

from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import StubReasoner
from nyrel.runtime.machine import State


def born(seed=21):
    orchestrator = Orchestrator(reasoner=StubReasoner(), rng=np.random.default_rng(seed))
    assert orchestrator.run_genesis(max_iterations=64).converged
    return orchestrator


def backup_of(path):
    return path.with_name(path.name + ".bak")


# ── E1: durable, with a backup ──────────────────────────────────────────────

def test_a_save_is_flushed_to_disk_before_it_replaces_the_old_one(tmp_path, monkeypatch):
    synced = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real(fd))[1])
    born().save(tmp_path / "her_state.json")
    assert synced, "nothing was flushed to disk"


def test_the_previous_save_is_kept_as_a_backup(tmp_path):
    her = born()
    path = tmp_path / "her_state.json"
    her.save(path)
    first = path.read_text(encoding="utf-8")
    her.take_turn("a second save follows this", 0.1)
    her.save(path)
    assert backup_of(path).read_text(encoding="utf-8") == first
    assert path.read_text(encoding="utf-8") != first


def test_an_unreadable_save_falls_back_to_the_backup_and_says_so(tmp_path, caplog, capsys):
    her = born()
    path = tmp_path / "her_state.json"
    her.save(path)
    her.take_turn("this turn is lost with the broken save", 0.1)
    her.save(path)
    path.write_text(path.read_text(encoding="utf-8")[:500], encoding="utf-8")   # cut by a power loss
    with caplog.at_level(logging.WARNING):
        restored = Orchestrator.restore(path, reasoner=StubReasoner())
    assert restored.restored_from_backup                               # on the instance
    assert "backup" in caplog.text and "backup" in capsys.readouterr().err   # logged and printed
    assert len(restored.substrate) == len(born().substrate)            # the earlier life, whole


def test_a_missing_save_with_a_backup_is_restored_from_the_backup_loudly(tmp_path, caplog):
    her = born()
    path = tmp_path / "her_state.json"
    her.save(path)
    her.save(path)
    path.unlink()
    with caplog.at_level(logging.WARNING):
        restored = Orchestrator.restore(path, reasoner=StubReasoner())
    assert restored.restored_from_backup and "backup" in caplog.text


def test_an_unreadable_save_with_no_backup_is_refused_never_a_fresh_start(tmp_path):
    path = tmp_path / "her_state.json"
    born().save(path)
    path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable"):
        Orchestrator.restore(path, reasoner=StubReasoner())


def test_the_entry_point_restores_from_a_backup_when_the_main_save_is_gone(tmp_path):
    import app
    from tests.test_entry import SteeringStandIn

    path = tmp_path / "her_state.json"
    her = born()
    her.save(path)
    her.save(path)
    path.unlink()
    worker, _ = app.build(backend=SteeringStandIn(), rng=np.random.default_rng(3), state_path=path)
    try:
        assert worker.query(lambda o: len(o.substrate)).result(timeout=60) == len(her.substrate)
    finally:
        worker.close(timeout=10)


# ── E2: a failed save is loud ───────────────────────────────────────────────

def test_a_failed_save_is_printed_and_logged_with_its_reason(tmp_path, caplog, capsys):
    from nyrel.runtime.worker import LLMWorker

    class Backend:
        aborts = False

        def clear_abort(self):
            pass

    blocked = tmp_path / "her_state.json"
    blocked.mkdir()                                       # a directory where the file must go
    worker = LLMWorker(born(), Backend(), state_path=blocked)
    try:
        with caplog.at_level(logging.ERROR):
            worker.take_turn("hello", 0.1).result(timeout=60)
            worker.query(lambda _: None).result(timeout=60)
    finally:
        worker.close(timeout=10)
    assert worker.save_failures == 1
    assert "save FAILED" in caplog.text and str(blocked) in caplog.text
    assert "save FAILED" in capsys.readouterr().err


# ── E3: non-finite values are refused where they enter ──────────────────────

@pytest.mark.parametrize("loudness", [math.nan, math.inf, -math.inf])
def test_a_non_finite_loudness_is_refused_before_anything_about_her_moves(loudness):
    her = born()
    before = (her.state, her._reflex.state_dict(), len(her.log), len(her.substrate),
              her.substrate.main_emotion)
    with pytest.raises(ValueError, match="loudness"):
        her.take_turn("hello there friend", loudness)
    assert (her.state, her._reflex.state_dict(), len(her.log), len(her.substrate),
            her.substrate.main_emotion) == before
    her.take_turn("a normal sentence", 0.1)                 # the reproduced case: she goes on
    assert her.state is State.ACTIVE


def test_a_save_refuses_a_non_finite_value_rather_than_writing_it(tmp_path):
    her = born()
    her._reflex._scale._smoothed[:] = math.nan             # as if one had slipped in
    with pytest.raises(ValueError, match="non-finite"):
        her.save(tmp_path / "her_state.json")
    assert not (tmp_path / "her_state.json").exists()


def test_a_save_holding_a_non_finite_value_is_unreadable(tmp_path):
    path = tmp_path / "her_state.json"
    born().save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["reflex"]["scale"]["smoothed"] = [float("nan")]
    path.write_text(json.dumps(payload), encoding="utf-8")                 # json writes NaN
    with pytest.raises(ValueError, match="unreadable"):
        Orchestrator.restore(path, reasoner=StubReasoner())
