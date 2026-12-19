"""The language-model layer (§12).

The only package in `nyrel/` permitted to call a model. Everything below it is
classical ML by construction, and this exists to satisfy the `Reasoner`
protocol the runtime already depends on — so the seam is proven before the
nondeterminism arrives.

Her reasoner is `TurnReasoner` (nyrel.llm.turns): role turns in, text out (R2, R7).
"""

from nyrel import config
from nyrel.llm.backend import Backend
from nyrel.llm.emission import EmissionError
from nyrel.llm.ollama import OllamaBackend
from nyrel.llm.turns import TurnReasoner

__all__ = [
    "Backend",
    "EmissionError",
    "OllamaBackend",
    "TurnReasoner",
    "select_backend",
]


def select_backend(name: str | None = None) -> Backend:
    """The backend `config.LLM_BACKEND` names, constructed — FOR MEASUREMENT TOOLS.

    Not how she is built: `app.build` constructs her on llama.cpp and never reads this
    switch (R10).

    `LlamaCppBackend` is imported inside the branch rather than at module scope:
    importing `llama_cpp` pulls a multi-gigabyte native library, and the
    stub-tier suite imports this package without needing a model at all.

    An unknown name raises rather than falling back to a default. A silent
    fallback would mean a typo in the selector ran the whole system on the other
    backend and reported nothing, which is the shape of failure this swap exists
    to avoid.
    """
    chosen = (name or config.LLM_BACKEND).strip().lower()
    if chosen == "ollama":
        return OllamaBackend()
    if chosen == "llamacpp":
        from nyrel.llm.llamacpp import LlamaCppBackend

        return LlamaCppBackend()
    raise ValueError(
        f"unknown LLM_BACKEND {chosen!r}; expected 'ollama' or 'llamacpp'"
    )
