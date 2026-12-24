"""The single LLM worker: one thread owns the Orchestrator, and every call goes through it.

**Why one, and why the Orchestrator is inside it.** There is one llama.cpp context. A control
vector is installed on it for one generation and cleared after, so two generations running at
once would steer one Micro-AI with the other's coordinate -- and the prompt-cache bookkeeping
assumes one caller too. The Orchestrator has no locks, and every entry point (`take_turn`,
`idle_tick`, `escalate_silence`, `run_genesis`) mutates shared state. So nothing outside this
worker calls the Orchestrator: other threads submit a request and get a `Future`, and the worker
runs requests one at a time, in order. Reads of Orchestrator state go through the same queue
(`query`), so no thread ever sees state halfway through a turn.

**Abort works from any thread, the audio thread included.** `abort()` does nothing but set the
backend's abort request -- no lock, no queue, no waiting -- and llama.cpp's abort callback reads
it between graph computations, so a generation stops in well under a millisecond, and a prompt
evaluation within tens of milliseconds (phase 0: 0.3 ms and 33.5 ms). The generation raises
`GenerationAborted`; the backend clears the control vector in its `finally`; the Orchestrator's
own exception handling discards the outstanding decision; the request's Future carries the
exception.

**The request is cleared per JOB, not per generation.** A job can be more than one generation
(a turn reads his sentence, then replies). Were the request cleared at the start of each
generation, an abort arriving between two would be silently dropped and the next one run anyway. So the worker
clears it once, as a job starts, and a generation refuses to begin while it is set. An abort
with no job running is discarded when the next job starts.

**The carry snapshot is its own step, after the job that made it due** (LL.6, ruled for production
2026-12-19). At the D2 exit (and after a restore) the Orchestrator has a predicted carry; once that
job has completed and been saved, the worker hands it to the backend to pre-compute, while nothing
waits on it. It never runs while another request is queued, and his words stop it: a `take_turn`
submitted while it runs aborts it, so Micro-AI #2 keeps its priority. An aborted or failed warm
leaves no snapshot and changes nothing she is given; both are counted (`carry_aborted`,
`carry_failures`, `last_carry_error`), never swallowed.

**What this does not decide.** Whether to abort -- turning a continuous speech probability into
a discrete action -- is not here. See `nyrel.stt.vad`.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import Future
from typing import Any, Callable

ENTRY_POINTS = frozenset({"take_turn", "finish_turn", "idle_tick", "escalate_silence", "run_genesis"})

_STOP = object()


class WorkerClosed(RuntimeError):
    """A request was made after the worker was closed."""


class LLMWorker:
    def __init__(self, orchestrator, backend, state_path=None):
        """`state_path`, optional: where her whole state is saved after every completed entry
        point (L5, lead 2026-10-14). None saves nothing (tests, measurement harnesses)."""
        self._orchestrator = orchestrator
        self._backend = backend
        self._state_path = state_path
        self.save_failures = 0
        """Saves that raised. Counted and kept (`last_save_error`), never swallowed: a save
        that fails is a restart that would lose her, and the caller must be able to see it."""
        self.last_save_error: BaseException | None = None
        self._queue: queue.Queue = queue.Queue()
        self._closed = False
        self._busy = threading.Event()
        self.jobs_run = 0
        self._warming = threading.Event()
        self.carry_prepared: int | None = None
        """Tokens the last completed carry snapshot holds (DIAGNOSTIC)."""
        self.carry_aborted = 0
        self.carry_failures = 0
        self.last_carry_error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="nyrel-llm-worker", daemon=True)
        self._thread.start()

    # ── requests, from any thread ───────────────────────────────────────────
    def submit(self, method: str, *args: Any, **kwargs: Any) -> Future:
        if method not in ENTRY_POINTS:
            raise ValueError(f"{method!r} is not an Orchestrator entry point; allowed: {sorted(ENTRY_POINTS)}")
        future = self._enqueue(lambda orc: getattr(orc, method)(*args, **kwargs), persists=True)
        if method == "take_turn" and self._warming.is_set() and getattr(self._backend, "aborts", False):
            self._backend.abort()               # his words come first: the warm is only a speed-up
        return future

    def query(self, read: Callable[[Any], Any]) -> Future:
        """Read Orchestrator state between jobs, never during one."""
        return self._enqueue(read)

    def take_turn(self, utterance: str, amplitude: float, defer_reply: bool = False) -> Future:
        """`defer_reply` (the listening loop): her reply is written by `finish_turn`, as far as she
        actually said it (the lead's decision of 2026-10-22)."""
        if defer_reply:
            return self.submit("take_turn", utterance, amplitude, defer_reply=True)
        return self.submit("take_turn", utterance, amplitude)

    def finish_turn(self, spoken: str) -> Future:
        return self.submit("finish_turn", spoken)

    def idle_tick(self) -> Future:
        return self.submit("idle_tick")

    def escalate_silence(self) -> Future:
        return self.submit("escalate_silence")

    def run_genesis(self, **kwargs: Any) -> Future:
        return self.submit("run_genesis", **kwargs)

    @property
    def busy(self) -> bool:
        return self._busy.is_set()

    def abort(self) -> float:
        """Request that the running generation stop. Returns how long the request took, in s.

        Lock-free and non-blocking, so it is safe to call from a real-time audio callback.
        """
        if not self._backend.aborts:
            raise NotImplementedError(f"{type(self._backend).__name__} cannot abort a generation in progress")
        start = time.perf_counter()
        self._backend.abort()
        return time.perf_counter() - start

    def close(self, timeout: float | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(_STOP)
        self._thread.join(timeout)

    # ── the worker thread ───────────────────────────────────────────────────
    def _enqueue(self, job: Callable[[Any], Any], persists: bool = False) -> Future:
        if self._closed:
            raise WorkerClosed("the LLM worker is closed")
        future: Future = Future()
        self._queue.put((job, future, persists))
        return future

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            job, future, persists = item
            if not future.set_running_or_notify_cancel():
                continue
            self._busy.set()
            # Setup is inside the `try` with the job. `clear_abort()` used to run before it,
            # so an exception there killed this thread and left every caller's Future
            # RUNNING forever -- visible to a caller only as a timeout. A setup failure is
            # now that job's failure: it reaches that job's Future, the job does not run
            # (its abort state is unknown), and the worker goes on to the next one.
            completed = False
            try:
                self._backend.clear_abort()
                future.set_result(job(self._orchestrator))
                completed = True
            except BaseException as error:          # the Future carries every failure
                future.set_exception(error)
            finally:
                # L5: after an entry point that COMPLETED, her state is saved — after the
                # result is handed back, so a reply never waits on the disk; the next job waits
                # instead, and `close()` joins this thread, so a clean shutdown always saves.
                # A failed job saves nothing: the save stays the last completed state, and
                # whatever a failed job moved (a loudness scale, say) is saved with the next.
                if completed and persists and self._state_path is not None:
                    try:
                        self._orchestrator.save(self._state_path)
                    except BaseException as error:
                        self.save_failures += 1
                        self.last_save_error = error
                        # E2 (2026-10-19): loud, not only counted — nothing read the count, so
                        # a full disk or a locked file would have lost her life silently.
                        from nyrel.runtime.durable import report

                        report(f"her save FAILED ({self._state_path}): {type(error).__name__}: "
                               f"{error}. Everything since the last good save exists only in "
                               f"memory until a save succeeds.", level=logging.ERROR)
                if completed and persists:
                    self._prepare_carry()
                self._busy.clear()
                self.jobs_run += 1

    def _prepare_carry(self) -> None:
        """LL.6: pre-compute the predicted carry, if one is due and nothing is queued."""
        prepare = getattr(self._orchestrator, "prepare_carry", None)
        if prepare is None:
            return
        self._warming.set()
        try:
            if not self._queue.empty():
                return                          # a request is waiting: it goes first, the warm waits
            held = prepare()
            if held is not None:
                self.carry_prepared = held
        except BaseException as error:
            from nyrel.llm.backend import GenerationAborted

            if isinstance(error, GenerationAborted):
                self.carry_aborted += 1
            else:
                self.carry_failures += 1
                self.last_carry_error = error
                from nyrel.runtime.durable import report

                report(f"the carry snapshot failed: {type(error).__name__}: {error}. Nothing she is "
                       f"given changes; his next words are read without it.", level=logging.WARNING)
        finally:
            self._warming.clear()
