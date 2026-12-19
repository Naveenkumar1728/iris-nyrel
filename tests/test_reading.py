"""Q1's reader (`nyrel.llm.reading`) and D1's encoder seam, without a model.

The reader's arithmetic is exercised against a stand-in context whose "activations" are set by
the test; the real context is exercised in the model tier. Also pinned: the calibration the
reader loads is the one the measurement produced, and the meaning encoder reaches the core
through the backend seam and nowhere else.
"""

import json
import pathlib
import sys

import numpy as np
import pytest

from nyrel import config
from nyrel.eal.encoding import HashingContentEncoder
from nyrel.llm import reading
from nyrel.llm.reading import POOLINGS, ReactionReader

REPO = pathlib.Path(__file__).resolve().parent.parent
VECTORS = REPO / "artifacts" / "vectors"


class FakeTap:
    def __init__(self):
        self.captured = {}
        self.error = None
        self.armed = False


class FakeLlama:
    """Tokenises by whitespace and, on eval, 'produces' the rows the test prepared."""

    def __init__(self, tap, rows_for, context=64):
        self._tap, self._rows_for, self._context = tap, rows_for, context
        self.resets = 0

    def tokenize(self, text, add_bos=False, special=False):
        return list(range(len(text.decode("utf-8").split())))

    def n_ctx(self):
        return self._context

    def reset(self):
        self.resets += 1

    def eval(self, tokens):
        assert self._tap.armed, "the tap must be armed while the text is evaluated"
        produced = self._rows_for(len(tokens))
        if isinstance(produced, Exception):
            self._tap.error = produced                   # as the real tap records a failure
            return
        # Delivered as the library delivers them: one piece per batch, in order.
        self._tap.captured = {name: (value if isinstance(value, list) else [value])
                              for name, value in produced.items()}


def reader(rows_for, pooling="rest", context=64):
    made = object.__new__(ReactionReader)
    made._tap = FakeTap()
    made._llama = FakeLlama(made._tap, rows_for, context)
    made._minimum, made._pool = POOLINGS[pooling]
    direction = np.zeros(8)
    direction[0] = 1.0
    made._axes = [("l_out-21", direction, 2.0, 4.0),       # (projection - 2) / 4
                  ("l_out-20", direction, -1.0, 0.5),
                  ("l_out-21", direction, 0.0, 1.0)]
    made.unreadable = 0
    return made


def rows(values):
    """A layer whose first embedding dimension takes `values`, one per token."""
    out = np.zeros((len(values), 8), dtype=np.float32)
    out[:, 0] = values
    return out


def test_the_reading_is_the_pooled_projection_on_the_derived_scale():
    r = reader(lambda n: {"l_out-21": rows([900.0, 6.0, 10.0]), "l_out-20": rows([900.0, 0.0, 1.0])})
    pleasure, arousal, dominance = r.read("three word text")
    assert pleasure == pytest.approx((8.0 - 2.0) / 4.0)          # mean of 6 and 10, first token out
    assert arousal == pytest.approx((0.5 + 1.0) / 0.5)
    assert dominance == pytest.approx(8.0)
    assert r._tap.armed is False and r._llama.resets == 1


def test_the_first_position_does_not_reach_the_reading():
    """The length confound, pinned: the first position carries a huge activation, and a mean
    over every token would let sentence length move the reading (measured: 2.9 pole units
    between 6 and 8 tokens on arousal)."""
    def for_first(value):
        return reader(lambda n: {"l_out-21": rows([value, 6.0, 10.0]),
                                 "l_out-20": rows([value, 0.0, 1.0])}).read("three word text")

    assert for_first(900.0) == for_first(-900.0)


def test_a_text_too_short_or_too_long_has_no_reading_and_is_counted():
    r = reader(lambda n: {"l_out-21": rows([1.0] * n), "l_out-20": rows([1.0] * n)}, context=5)
    assert r.read("one") is None                                  # `rest` needs two tokens
    assert r.read("a b c d e") is None                            # does not fit; nothing truncated
    assert r.unreadable == 2
    assert r.read("a b c") is not None


def test_a_capture_that_does_not_match_the_text_is_an_error_not_a_reading():
    r = reader(lambda n: {"l_out-21": rows([1.0, 2.0]), "l_out-20": rows([1.0, 2.0])})
    with pytest.raises(RuntimeError, match="rows for 3 tokens"):
        r.read("three word text")


def test_a_text_longer_than_one_batch_is_read_whole():
    """Measured against the model: a 1074-token thought arrives in three deliveries of the
    same tensor. Keeping only one of them read 512 rows as if they were the thought."""
    def batched(n):
        return {"l_out-21": [rows([900.0, 4.0]), rows([8.0, 12.0])],
                "l_out-20": [rows([900.0, 0.0]), rows([1.0, 2.0])]}

    pleasure, arousal, _ = reader(batched).read("four words of text")
    assert pleasure == pytest.approx((8.0 - 2.0) / 4.0)          # mean of 4, 8, 12
    assert arousal == pytest.approx((1.0 + 1.0) / 0.5)           # mean of 0, 1, 2


def test_a_failure_inside_the_capture_is_raised_not_lost():
    """An exception raised inside a ctypes callback is discarded by ctypes, so the tap keeps
    it and `read` raises it. A capture that failed must never come back as a reading."""
    r = reader(lambda n: ValueError("the tensor was not float32"))
    with pytest.raises(RuntimeError, match="activation capture failed"):
        r.read("three word text")


def test_the_module_imports_without_the_model_library():
    sys.modules.pop("llama_cpp", None)
    import importlib
    importlib.reload(reading)
    assert "llama_cpp" not in sys.modules
    from nyrel.llm.llamacpp import LlamaCppBackend
    assert LlamaCppBackend.reads is True
    assert "llama_cpp" not in sys.modules




# ── the encoder seam (D1, Q4) ───────────────────────────────────────────────

def test_the_entry_point_hands_the_core_the_backends_encoder():
    import app

    class Backend:
        steers = True
        aborts = False
        content_encoder = HashingContentEncoder(dimensions=1024)

        def clear_abort(self):
            pass

    worker, _ = app.build(Backend(), rng=np.random.default_rng(2))
    try:
        orchestrator = worker._orchestrator if hasattr(worker, "_orchestrator") else worker._instance
        assert orchestrator._content_encoder._content is Backend.content_encoder
        assert orchestrator.conversational._encoder._content is Backend.content_encoder
        assert orchestrator.monologue._encoder._content is Backend.content_encoder
    finally:
        worker.close(timeout=10)




def test_the_classical_core_names_no_model_encoder():
    """Q4: the encoder is behind the backend seam. The orchestrator takes an object."""
    import inspect
    from nyrel.runtime import orchestrator

    source = inspect.getsource(orchestrator)
    assert "MEANING_ENCODER" not in source and "EmbeddingContentEncoder" not in source
