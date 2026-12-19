"""The confidence tap (nyrel.llm.confidence) and how its trace reaches the reasoner. No model.

Logits and token ids are synthetic and set explicitly; nothing here loads llama.cpp.
"""

import warnings

import numpy as np
import pytest

from nyrel.emotion.pad import PADCoordinate
from nyrel.llm.confidence import ConfidenceTap, GenerationTrace
from nyrel.llm.ollama import OllamaBackend
from nyrel.llm.turns import TurnReasoner
from nyrel.runtime.reasoner import Turn
from nyrel.voice import delivery

VOCAB = ["", " al", "pha", " be", "ta", "\n"]


def logits_for(step):
    rng = np.random.default_rng(1000 + step)
    return rng.normal(0.0, 2.5, size=len(VOCAB)).astype(np.float32)


def run_tap(chosen, final_call=True):
    """Drive a tap the way the sampler does: one call per sampled position."""
    tap = ConfidenceTap()
    history = [5, 5]
    seen = []
    for step, token in enumerate(chosen):
        x = logits_for(step)
        seen.append(x.copy())
        out = tap(np.array(history), x)
        assert out is x and np.array_equal(out, seen[-1])       # a reader, never a writer
        history.append(token)
    if final_call:
        tap(np.array(history), logits_for(len(chosen)))         # the end-of-turn sampling call
    return tap, seen


def test_the_tap_records_exact_entropy_and_chosen_logprob_from_raw_logits():
    chosen = [1, 2, 3, 4]
    tap, seen = run_tap(chosen)
    for step, token in enumerate(chosen):
        x = seen[step].astype(np.float64)
        logp = x - np.log(np.exp(x).sum())
        assert tap.entropy_nats[step] == pytest.approx(float(-(np.exp(logp) * logp).sum()), abs=1e-9)
        assert tap.logprob_chosen[step] == pytest.approx(float(logp[token]), abs=1e-9)


def test_a_trace_pairs_every_token_with_its_confidence_and_concatenates_to_the_reply():
    chosen = [1, 2, 3, 4]
    tap, _ = run_tap(chosen)
    trace = tap.trace(" alpha beta", chosen, lambda t: VOCAB[t].encode("utf-8"))
    assert isinstance(trace, GenerationTrace)
    assert "".join(trace.tokens) == " alpha beta"
    assert len(trace.tokens) == len(trace.logprob_chosen) == len(trace.entropy_nats) == 4


def test_a_generation_without_a_final_sampling_call_still_gets_its_last_logprob():
    chosen = [1, 2, 3, 4]
    tap, seen = run_tap(chosen, final_call=False)
    trace = tap.trace(" alpha beta", chosen, lambda t: VOCAB[t].encode("utf-8"))
    x = seen[-1].astype(np.float64)
    assert trace.logprob_chosen[-1] == pytest.approx(float(x[4] - np.log(np.exp(x).sum())), abs=1e-9)


def test_a_trace_that_does_not_match_its_reply_is_refused_not_repaired():
    chosen = [1, 2, 3, 4]
    tap, _ = run_tap(chosen)
    assert tap.trace(" alpha gamma", chosen, lambda t: VOCAB[t].encode("utf-8")) is None


def test_a_character_split_across_tokens_is_assigned_to_the_token_that_completes_it():
    word = "é".encode("utf-8")                         # two bytes
    pieces = {1: b"caf", 2: word[:1], 3: word[1:]}
    tap, _ = run_tap([1, 2, 3])
    trace = tap.trace("café", [1, 2, 3], lambda t: pieces[t])
    assert trace is not None and trace.tokens == ("caf", "", "é")


def trace_backend(reply):
    class Tracing:
        steers = True
        traces = True

        def __init__(self):
            self.last_trace = None

        def generate_turns(self, turns, temperature, coordinate=None):
            n = len(reply)
            self.last_trace = GenerationTrace(reply=reply, tokens=tuple(reply),
                                              logprob_chosen=tuple(-0.07 * (i % 3) for i in range(n)),
                                              entropy_nats=tuple(0.11 * (i % 5) for i in range(n)))
            return reply
    return Tracing()


def test_the_reasoner_carries_the_trace_of_the_reply_it_validated():
    """On her path since the revision: the reply is text only (R7), so the trace covers all of
    it — there is no JSON line after the words any more."""
    reply = "Something said."
    reasoned = TurnReasoner(trace_backend(reply)).reply(
        [Turn("the gate was left open", hers=False)], PADCoordinate(0.2, -0.1, 0.3))
    assert reasoned.trace is not None and reasoned.trace.reply == reply
    words = delivery.words_from_reasoned(reasoned)
    assert [w.text for w in words] == ["Something", "said."]


def test_a_stale_trace_from_another_reply_is_not_attached():
    reply = "Something said."
    backend = trace_backend("a different reply entirely")
    original = backend.generate_turns

    def generate_turns(turns, temperature, coordinate=None):
        original(turns, temperature, coordinate)       # records a trace of the other reply
        return reply
    backend.generate_turns = generate_turns
    reasoned = TurnReasoner(backend).reply(
        [Turn("the gate was left open", hers=False)], PADCoordinate(0.2, -0.1, 0.3))
    assert reasoned.trace is None
    assert delivery.words_from_reasoned(reasoned) is None


def test_ollama_declares_it_records_no_confidence_and_says_so_at_construction():
    assert OllamaBackend.traces is False and OllamaBackend.last_trace is None
    with pytest.warns(RuntimeWarning, match="no per-token confidence"):
        OllamaBackend()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        OllamaBackend(announce=False)
