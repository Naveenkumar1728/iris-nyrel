"""R10: the one place her running instance is built.

**Steered llama.cpp only.** Under R7 emotion reaches her through control vectors and nothing
else, and `OllamaBackend` ignores every vector it is handed (`OllamaBackend.generate`, nyrel/llm/ollama.py), so on
that path she would receive no emotion at all. A backend that cannot steer is therefore refused
here, not warned about.

**No switch.** `config.LLM_BACKEND` still defaults to "ollama" because the measurement tools
select backends through it; this module does not read it, and a test asserts that it cannot.
`OllamaBackend` stays in the repository for those tools and for the historical measurements
taken through it -- it is simply not a way to build her.

**Outside nyrel/**, per R15: this is where a model is constructed, and R15 keeps model
construction out of the core. The core is reached only through the seams it already exposes
(the Backend protocol, the reasoner, the worker).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nyrel import config
from nyrel.llm.llamacpp import LlamaCppBackend
from nyrel.llm.turns import TurnReasoner
from nyrel.runtime.monitor import ThoughtLog
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.worker import LLMWorker


STANDARD_STATE_PATH = object()
"""The default of `build(state_path=...)`: her standard save, `config.HER_STATE_PATH`, read when
`build` is CALLED (not when this module was imported), so it is the path in force at the time."""


def build(backend=None, *, rng: np.random.Generator | None = None,
          thought_log: str | None = None,
          state_path=STANDARD_STATE_PATH) -> tuple[LLMWorker, object]:
    """Her instance behind the single LLM worker, and the backend it runs on.

    `backend` exists for tests, which have no model; production passes nothing and gets
    `LlamaCppBackend`. Whatever is passed must be able to steer.

    `thought_log`, optional, is a file path for R9's monitoring log of her thoughts —
    kept outside the repository, since her thoughts can recall the lead's words.

    `state_path` (L5, lead 2026-10-14): where her whole state lives across restarts. **ON BY
    DEFAULT** (ruling of 2026-10-15: "a forgotten setting can never lose her life"): left out,
    it is the standard path `config.HER_STATE_PATH`. If a save is there she is RESTORED from it
    (`Orchestrator.restore`, which refuses anything that is not a whole save, so an old or
    partial file stops her from starting rather than starting her afresh); if there is none,
    this is her first life. The worker then saves after every completed entry point. Opting out
    is explicit: `state_path=None` persists nothing — for measurement harnesses that build
    throwaway instances. (Tests run with the standard path redirected to a tmp file:
    `conftest.py`.)
    """
    if state_path is STANDARD_STATE_PATH:
        state_path = config.HER_STATE_PATH
    backend = backend if backend is not None else LlamaCppBackend()
    if not getattr(backend, "steers", False):
        raise ValueError(
            f"{type(backend).__name__} cannot steer, so it would deliver no emotion under R7 "
            f"(emotion by control vector only); her entry point builds on llama.cpp only")
    # The meaning encoder sits behind the backend seam (Q4, D1): the backend holds it and
    # the core is handed the object. A backend without one (a test double) leaves the core
    # on its model-free default.
    arguments = dict(reasoner=TurnReasoner(backend), rng=rng,
                     monitor=ThoughtLog(thought_log) if thought_log else None,
                     content_encoder=getattr(backend, "content_encoder", None))
    # A missing main save with a backup beside it is restored from the backup, loudly (E1).
    if state_path is not None and (Path(state_path).exists()
                                   or Path(f"{state_path}.bak").exists()):
        orchestrator = Orchestrator.restore(state_path, **arguments)
    else:
        orchestrator = Orchestrator(**arguments)
    return LLMWorker(orchestrator, backend, state_path=state_path), backend
