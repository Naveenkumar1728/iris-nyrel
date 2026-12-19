"""The single LLM worker: serial access to the Orchestrator, and abort from any thread. No model."""

import threading
import time

import pytest

from nyrel.llm.backend import GenerationAborted
from nyrel.runtime.worker import LLMWorker, WorkerClosed


class AbortableBackend:
    aborts = True

    def __init__(self):
        self.requested = threading.Event()
        self.cleared = 0

    def abort(self):
        self.requested.set()

    def clear_abort(self):
        self.requested.clear()
        self.cleared += 1


class RecordingOrchestrator:
    """Entry points that take time and record when they ran, like a real turn does."""

    def __init__(self, backend, seconds=0.05):
        self.backend = backend
        self.seconds = seconds
        self.spans = []
        self.threads = set()
        self.turns = 0

    def take_turn(self, utterance, amplitude):
        start = time.perf_counter()
        self.threads.add(threading.get_ident())
        deadline = start + self.seconds
        while time.perf_counter() < deadline:          # "generating"
            if self.backend.requested.is_set():
                raise GenerationAborted("stopped mid-generation")
            time.sleep(0.001)
        self.turns += 1
        self.spans.append((start, time.perf_counter()))
        return f"heard {utterance} at {amplitude}"

    def idle_tick(self):
        return 0.37


def test_calls_from_many_threads_run_one_at_a_time_on_one_thread():
    backend = AbortableBackend()
    orchestrator = RecordingOrchestrator(backend)
    worker = LLMWorker(orchestrator, backend)
    futures = []
    callers = [threading.Thread(target=lambda i=i: futures.append(worker.take_turn(f"line {i}", 0.1 * i)))
               for i in range(6)]
    for c in callers:
        c.start()
    for c in callers:
        c.join()
    results = [f.result(timeout=5) for f in futures]
    worker.close(timeout=5)
    assert len(results) == 6
    assert len(orchestrator.threads) == 1 and threading.get_ident() not in orchestrator.threads
    spans = sorted(orchestrator.spans)
    assert all(a_end <= b_start for (_, a_end), (b_start, _) in zip(spans, spans[1:])), "two turns overlapped"


def test_a_query_reads_state_between_jobs_not_during_one():
    backend = AbortableBackend()
    orchestrator = RecordingOrchestrator(backend, seconds=0.1)
    worker = LLMWorker(orchestrator, backend)
    turn = worker.take_turn("alpha", 0.3)
    seen = worker.query(lambda orc: orc.turns)
    assert turn.result(timeout=5) and seen.result(timeout=5) == 1
    worker.close(timeout=5)


def test_only_entry_points_may_be_submitted():
    backend = AbortableBackend()
    worker = LLMWorker(RecordingOrchestrator(backend), backend)
    with pytest.raises(ValueError, match="entry point"):
        worker.submit("substrate")
    worker.close(timeout=5)
    with pytest.raises(WorkerClosed):
        worker.idle_tick()


def test_abort_from_another_thread_stops_the_running_job_and_the_next_job_runs():
    backend = AbortableBackend()
    orchestrator = RecordingOrchestrator(backend, seconds=5.0)
    worker = LLMWorker(orchestrator, backend)
    turn = worker.take_turn("alpha", 0.2)
    while not worker.busy:
        time.sleep(0.001)
    requested = worker.abort()
    started = time.perf_counter()
    with pytest.raises(GenerationAborted):
        turn.result(timeout=5)
    assert time.perf_counter() - started < 1.0
    assert requested < 0.01                                   # the request itself never waits
    orchestrator.seconds = 0.01
    assert worker.take_turn("beta", 0.2).result(timeout=5) == "heard beta at 0.2"
    worker.close(timeout=5)


def test_an_abort_with_no_job_running_is_discarded_when_the_next_job_starts():
    backend = AbortableBackend()
    orchestrator = RecordingOrchestrator(backend, seconds=0.01)
    worker = LLMWorker(orchestrator, backend)
    worker.abort()
    assert worker.take_turn("alpha", 0.2).result(timeout=5) == "heard alpha at 0.2"
    assert backend.cleared >= 1
    worker.close(timeout=5)


def test_a_backend_that_cannot_abort_says_so():
    backend = AbortableBackend()
    backend.aborts = False
    worker = LLMWorker(RecordingOrchestrator(backend), backend)
    with pytest.raises(NotImplementedError):
        worker.abort()
    worker.close(timeout=5)


def test_a_failure_reaches_the_caller_through_the_future():
    backend = AbortableBackend()
    orchestrator = RecordingOrchestrator(backend)
    orchestrator.idle_tick = lambda: (_ for _ in ()).throw(ValueError("placeholder failure"))
    worker = LLMWorker(orchestrator, backend)
    with pytest.raises(ValueError, match="placeholder failure"):
        worker.idle_tick().result(timeout=5)
    assert worker.take_turn("alpha", 0.1).result(timeout=5)          # the worker survives it
    worker.close(timeout=5)


class ClearFailsOnce(AbortableBackend):
    """A backend whose `clear_abort` raises the first time -- job SETUP failing, not the job."""

    def __init__(self):
        super().__init__()
        self.failed = False

    def clear_abort(self):
        if not self.failed:
            self.failed = True
            raise RuntimeError("clear_abort could not reset the abort request")
        super().clear_abort()


def test_a_setup_failure_reaches_that_jobs_future_within_a_bounded_time():
    """Found 2026-09-23: `clear_abort()` ran before the worker's `try`, so an exception there
    killed the thread and every caller's Future stayed RUNNING forever -- a test saw only a
    timeout. Setup failures must reach the Future exactly as job failures do."""
    backend = ClearFailsOnce()
    orchestrator = RecordingOrchestrator(backend)
    worker = LLMWorker(orchestrator, backend)
    with pytest.raises(RuntimeError, match="could not reset"):
        worker.take_turn("alpha", 0.1).result(timeout=5)
    assert orchestrator.turns == 0, "the job ran although its setup failed"
    worker.close(timeout=5)


def test_the_same_worker_serves_the_next_job_after_a_setup_failure():
    backend = ClearFailsOnce()
    orchestrator = RecordingOrchestrator(backend)
    worker = LLMWorker(orchestrator, backend)
    with pytest.raises(RuntimeError):
        worker.take_turn("alpha", 0.1).result(timeout=5)
    assert worker.take_turn("beta", 0.2).result(timeout=5) == "heard beta at 0.2"
    assert orchestrator.turns == 1
    assert not worker.busy
    worker.close(timeout=5)
