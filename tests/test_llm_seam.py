"""The model seam, tested without a model (§12; revised 2026-09-29).

Before the revision this file tested `parse_emission`: the model's reply was split into prose
and a PAD coordinate, and the coordinate's range was enforced here. R7 removed emitted
coordinates entirely — emotion reaches her by control vector only and nothing comes back but
words — so there is no coordinate to parse or to refuse, and those tests went with the code
they tested. What the seam still validates is the text itself, and that is in
`tests/test_turn_reasoner.py`. What stays here is backend selection.
"""

import pytest

from nyrel.llm import OllamaBackend, TurnReasoner, select_backend
from nyrel.runtime.reasoner import Reasoner


class Steering:
    steers = True

    def generate_turns(self, turns, temperature, coordinate=None):
        return "Something said."


def test_the_real_reasoner_satisfies_the_protocol_the_stub_proved():
    # The seam is the point: everything above it was tested against this interface before
    # the model existed. R1 removed `summarize`; the two voices that remain are these.
    reasoner: Reasoner = TurnReasoner(Steering())
    for method in ("reply", "think"):
        assert callable(getattr(reasoner, method))
    assert not hasattr(reasoner, "summarize")


def test_no_emission_parser_remains():
    """R7: no emotion JSON anywhere. The parser is gone, not merely unused."""
    import nyrel.llm.emission as emission
    import nyrel.llm.ollama as ollama

    for module in (emission, ollama):
        for name in ("parse_emission", "AXES", "COORDINATE_FORMAT", "OllamaReasoner"):
            assert not hasattr(module, name), f"{module.__name__}.{name} is still present"


# ── backend selection ───────────────────────────────────────────────────────


def test_select_backend_returns_the_configured_transport():
    assert isinstance(select_backend("ollama"), OllamaBackend)


def test_select_backend_refuses_an_unknown_name_rather_than_defaulting():
    """A silent fallback is the failure this whole swap exists to avoid.

    A typo in the selector would otherwise run the entire system on the other
    backend and report nothing — and the two are not known to be equivalent,
    so every measurement taken afterwards would be attributed to the wrong one.
    """
    with pytest.raises(ValueError, match="unknown LLM_BACKEND"):
        select_backend("ollma")


def test_selecting_ollama_does_not_import_llama_cpp():
    """The stub tier imports this package and needs no model.

    `llama_cpp` pulls a multi-gigabyte native library, so it is imported inside
    the branch that needs it rather than at module scope.
    """
    import sys

    sys.modules.pop("llama_cpp", None)
    select_backend("ollama")
    assert "llama_cpp" not in sys.modules


def test_the_llamacpp_backend_module_imports_without_the_library():
    # Importing the module must not pull the library either — only constructing
    # the backend may.
    import sys

    sys.modules.pop("llama_cpp", None)
    import nyrel.llm.llamacpp  # noqa: F401

    assert "llama_cpp" not in sys.modules
