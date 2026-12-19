"""R10: one production entry point, and it builds her on the steered llama.cpp path only."""

import numpy as np
import pytest

import app
from nyrel.llm.ollama import OllamaBackend
from nyrel.runtime.worker import LLMWorker


class SteeringStandIn:
    """Satisfies the parts of the Backend protocol the entry point checks. No model."""

    steers = True
    aborts = True

    def abort(self):
        pass

    def clear_abort(self):
        pass

    def generate(self, prompt, temperature, coordinate=None, head=None):
        raise AssertionError("building her must not generate anything")


def test_the_entry_point_refuses_a_backend_that_cannot_steer():
    """Ollama ignores every control vector (ollama.py:204), so under R7 -- emotion by vector
    only -- it would deliver no emotion at all. Refused, not warned."""
    with pytest.raises(ValueError, match="cannot steer"):
        app.build(backend=OllamaBackend(announce=False))


def test_the_entry_point_builds_her_on_a_steering_backend():
    worker, backend = app.build(backend=SteeringStandIn(), rng=np.random.default_rng(0))
    try:
        assert isinstance(worker, LLMWorker)
        assert backend.steers
    finally:
        worker.close(timeout=5)


def test_with_no_backend_given_it_constructs_llamacpp_and_nothing_else(monkeypatch):
    built = []

    class Recorded(SteeringStandIn):
        def __init__(self):
            built.append(type(self).__name__)

    monkeypatch.setattr(app.main, "LlamaCppBackend", Recorded)
    worker, backend = app.build(rng=np.random.default_rng(0))
    try:
        assert built == ["Recorded"]
    finally:
        worker.close(timeout=5)


def test_there_is_no_backend_switch_to_select():
    """Not a config lookup: the entry point must not consult `config.LLM_BACKEND`, whose
    default is still "ollama" for the measurement tools."""
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(app.main))
    # Identifiers in code only: the module's docstring names the switch to explain why it is
    # not read, and a text search would count that explanation as a use.
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
              for alias in node.names}
    assert not names & {"LLM_BACKEND", "select_backend"}
    # Since saving became on by default (ruling of 2026-10-15) the entry point reads ONE setting,
    # her standard save path, and no other: every `config.<x>` in it must be that one.
    read = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name) and node.value.id == "config"}
    assert read == {"HER_STATE_PATH"}
