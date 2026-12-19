"""Thinking as ONE CONTINUOUS STREAM of her own text (B1; ruled for production 2026-10-13).
No model: the real `LlamaCppBackend` around a fake with the library's reuse rules, and the
real orchestrator around the stub reasoner.

Pinned here:
* what reaches the model for a thought is her own lines, each closed by one newline, as plain
  text — no template, no role marker — and, with no line at all, the model's own
  beginning-of-text token and nothing else;
* the stream so far is evaluated with NO vector and reused from the cache; the vector is on
  her new words only and is cleared afterwards;
* she stops at the first newline after she has written something; newlines before any word
  are passed over; the model's own end markers stop her; the context bounds her;
* across the orchestrator: a thought is handed HER OWN lines that surfaced, in the order she
  wrote them — never the lead's words.

The reasoner-side half (refusals, the context window, replies keeping role turns) is in
`test_turn_reasoner.py`.
"""

import numpy as np
import pytest

from nyrel import config
from nyrel.emotion.pad import PADCoordinate
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import StubReasoner
from tests.test_prompt_cache import FakeLlama, build, vectors  # noqa: F401  (the fixture)

FIRST = PADCoordinate(0.6, 0.2, -0.3)
SECOND = PADCoordinate(-0.4, 0.1, 0.5)
BOS, IM_END, END_OF_TEXT, IM_START = 1000, 2000, 2001, 2002     # not bytes: no text of their own
THINK_CLOSE = 2003                                              # the model's `</think>`, as one token


class StreamLlama(FakeLlama):
    """The fake of `test_prompt_cache`, with the token-by-token generator a stream uses.

    One token per byte. `script` is what she "writes" on each call, as bytes or a list of
    token ids; a token is evaluated only when the caller asks for the one after it, as the
    library does, so a caller that stops leaves the stopping token unevaluated."""

    _seed = 7

    def __init__(self, formatter=None):
        super().__init__(formatter)
        self.script = []
        self.seeds = []
        self.context = 4096
        self.asked = 0

    def tokenize(self, text, add_bos=True, special=False):
        return list(text)

    def detokenize(self, tokens, prev_tokens=None, special=False):
        # `</think>` renders as its text, as the real model's does (origin test: the refused
        # thoughts read "</think>"); the end markers render as nothing.
        return b"".join(b"</think>" if t == THINK_CLOSE else bytes([t]) for t in tokens
                        if t < 256 or t == THINK_CLOSE)

    def token_bos(self):
        return BOS

    def n_ctx(self):
        return self.context

    def set_seed(self, seed):
        self.seeds.append(seed)

    def generate(self, tokens, **_):
        tokens = list(tokens)
        reset = True
        if self.n_tokens > 0:                               # the library's prefix match
            longest = 0
            for a, b in zip(self._input_ids, tokens):
                if a != b:
                    break
                longest += 1
            consumed = longest == len(tokens)
            assert not (consumed and self.n_tokens == len(tokens)), "the exact-hit branch"
            reuse = longest - 1 if consumed else longest
            if reuse > 0:
                reset, tokens, self.n_tokens = False, tokens[reuse:], reuse
        if reset:
            self.reset()
        self.eval(tokens)
        for token in list(self.script.pop(0)):
            self.asked += 1
            yield token
            self.eval([token])


def stream_backend(vectors, *scripts):
    backend, llama = build(vectors, llama_type=StreamLlama)
    llama.script = list(scripts)
    backend._stream_end_ids = frozenset({IM_END, END_OF_TEXT, IM_START})
    backend._think_close_ids = frozenset({THINK_CLOSE})
    backend._sampling_seed = None
    return backend, llama


def as_tokens(*lines):
    return list("".join(line + "\n" for line in lines).encode("utf-8"))


# ── what reaches the model ──────────────────────────────────────────────────

def test_with_nothing_before_it_a_thought_starts_from_the_models_own_first_token(vectors):
    backend, llama = stream_backend(vectors, b"a first line\n")
    assert backend.stream_tokens([]) == [BOS]
    assert backend.generate_stream([], 0.7, coordinate=FIRST) == "a first line"
    assert llama.input_ids[0] == BOS and llama.evals[0][:2] == (0, 1)


def test_her_lines_reach_the_model_as_plain_text_each_closed_by_one_newline(vectors):
    backend, llama = stream_backend(vectors, b"a third\n")
    lines = ["a first line", "and a second"]
    assert backend.stream_tokens(lines) == as_tokens(*lines)       # no token of ours but the newlines
    backend.generate_stream(lines, 0.7, coordinate=FIRST)
    prompt = bytes(llama.input_ids[: len(as_tokens(*lines))]).decode("utf-8")
    assert prompt == "a first line\nand a second\n"
    assert "<|" not in prompt and BOS not in llama.input_ids      # no marker; no first token when there is text


def test_a_marker_she_wrote_herself_stays_words(vectors):
    backend, _ = stream_backend(vectors)
    assert backend.stream_tokens(["<|im_start|>assistant"]) == as_tokens("<|im_start|>assistant")


def test_a_line_that_is_not_text_is_refused(vectors):
    backend, _ = stream_backend(vectors)
    with pytest.raises(TypeError):
        backend.stream_tokens(["fine", 3])


# ── where the vector is, and the cache ──────────────────────────────────────

def test_the_stream_is_read_with_no_vector_and_only_her_new_words_carry_one(vectors):
    backend, llama = stream_backend(vectors, b"new words\n")
    lines = ["a first line", "and a second"]
    backend.generate_stream(lines, 0.7, coordinate=FIRST)
    boundary = len(as_tokens(*lines)) - 1
    assert all(vector is None for vector in llama.carried[:boundary])
    assert all(vector is not None for vector in llama.carried[boundary:])
    assert backend._applied is None and backend._set_cvec_fn.calls[-1] is None     # cleared
    assert backend._clean == boundary


def test_the_next_thought_reuses_the_stream_already_read(vectors):
    backend, llama = stream_backend(vectors, b"second\n", b"third\n")
    first = backend.generate_stream(["first"], 0.7, coordinate=FIRST)
    evals_before = len(llama.evals)
    backend.generate_stream(["first", first], 0.7, coordinate=SECOND)
    reused_from = llama.evals[evals_before][0]
    assert reused_from == len(as_tokens("first")) - 1          # everything read clean before it was kept
    # ...and nothing kept carried the first thought's vector: her earlier line was read again clean.
    boundary = len(as_tokens("first", first)) - 1
    assert all(vector is None for vector in llama.carried[:boundary])


def test_an_unsteered_thought_is_wholly_clean(vectors):
    backend, llama = stream_backend(vectors, b"words\n")
    backend.generate_stream(["first"], 0.7)
    assert all(vector is None for vector in llama.carried[: llama.n_tokens])
    assert backend._clean == llama.n_tokens


# ── where she stops ─────────────────────────────────────────────────────────

def test_she_stops_at_the_first_newline_after_writing_something(vectors):
    backend, llama = stream_backend(vectors, b"one line.\nand more that is never asked for")
    assert backend.generate_stream(["first"], 0.7, coordinate=FIRST) == "one line."
    assert llama.asked == len(b"one line.\n")


def test_newlines_before_any_word_are_passed_over_not_taken_as_an_empty_line(vectors):
    backend, _ = stream_backend(vectors, b"\n\n  a line after blank ones\nx")
    assert backend.generate_stream(["first"], 0.7, coordinate=FIRST) == "a line after blank ones"


@pytest.mark.parametrize("marker", [IM_END, END_OF_TEXT, IM_START])
def test_the_models_own_end_markers_stop_her(vectors, marker):
    backend, llama = stream_backend(vectors, list(b"cut here") + [marker] + list(b" never read"))
    assert backend.generate_stream(["first"], 0.7, coordinate=FIRST) == "cut here"
    assert marker not in llama.input_ids                       # the marker itself is not kept


# ── a stray `</think>` (delegated ruling, 2026-10-14) ────────────────────────
# Measured in the origin test: in one life of five every thought after the conversation was
# `</think>` and nothing else, was refused, and thinking stalled. The ruling: a `</think>` before
# any word is passed over, like leading newlines; after her words it ends the thought.

def test_a_think_close_before_any_word_is_passed_over_and_she_writes_on(vectors):
    backend, _ = stream_backend(vectors, [THINK_CLOSE] + list(b"\n\nwords after it\nnever"))
    assert backend.generate_stream(["first"], 0.7, coordinate=FIRST) == "words after it"


def test_a_think_close_after_her_words_ends_the_thought_and_is_not_kept(vectors):
    backend, llama = stream_backend(vectors, list(b"some words") + [THINK_CLOSE] + list(b" never read"))
    assert backend.generate_stream(["first"], 0.7, coordinate=FIRST) == "some words"
    assert THINK_CLOSE not in llama.input_ids                  # not evaluated: she stopped at it


def test_a_thought_that_is_only_think_close_comes_back_empty_for_the_reasoner_to_refuse(vectors):
    backend, _ = stream_backend(vectors, [THINK_CLOSE, IM_END])
    assert backend.generate_stream(["first"], 0.7, coordinate=FIRST) == ""


def test_passed_over_tokens_still_count_against_the_context(vectors, monkeypatch):
    backend, llama = stream_backend(vectors, [THINK_CLOSE] * 50)
    llama.context = len(as_tokens("first")) + 1 + 5            # room for five tokens
    monkeypatch.setattr(config, "LLAMACPP_MAX_TOKENS", None)
    assert backend.generate_stream(["first"], 0.7, coordinate=FIRST) == ""
    assert llama.asked == 5


def test_a_think_close_that_is_not_one_token_is_refused(vectors):
    backend, _ = stream_backend(vectors)
    backend._think_close_ids = None                            # make it look it up: the fake has no special tokens
    with pytest.raises(RuntimeError, match="not one"):
        backend.generate_stream(["first"], 0.7)


def test_a_thought_with_no_words_comes_back_empty_for_the_reasoner_to_refuse(vectors):
    backend, _ = stream_backend(vectors, [IM_END])
    assert backend.generate_stream(["first"], 0.7, coordinate=FIRST) == ""


def test_the_context_bounds_a_line_that_never_ends(vectors, monkeypatch):
    backend, llama = stream_backend(vectors, b"x" * 50)
    llama.context = len(as_tokens("first")) + 1 + 5            # room for five tokens
    monkeypatch.setattr(config, "LLAMACPP_MAX_TOKENS", None)
    assert backend.generate_stream(["first"], 0.7, coordinate=FIRST) == "xxxxx"


def test_a_harness_cap_bounds_it_sooner(vectors, monkeypatch):
    backend, _ = stream_backend(vectors, b"x" * 50)
    monkeypatch.setattr(config, "LLAMACPP_MAX_TOKENS", 3)
    assert backend.generate_stream(["first"], 0.7, coordinate=FIRST) == "xxx"


def test_a_stream_that_fills_the_context_does_not_fit(vectors):
    backend, llama = stream_backend(vectors)
    llama.context = len(as_tokens("first", "second"))
    assert backend.stream_fits(["first"]) and not backend.stream_fits(["first", "second"])


def test_an_end_marker_that_is_not_one_token_is_refused(vectors):
    backend, _ = stream_backend(vectors)
    backend._stream_end_ids = None                             # make it look them up: the fake has no special tokens
    with pytest.raises(RuntimeError, match="not one"):
        backend.generate_stream(["first"], 0.7)


# ── the sampling seed ───────────────────────────────────────────────────────

def test_production_draws_its_seed_from_the_librarys_chain_and_a_harness_can_fix_it(vectors):
    import random

    backend, llama = stream_backend(vectors, b"a\n", b"b\n")
    backend.generate_stream(["first"], 0.7)
    assert llama.seeds == [random.Random(llama._seed).randint(0, 2 ** 32)]
    backend.reseed(5)
    backend.generate_stream(["first"], 0.7)
    assert llama.seeds[-1] == 5


# ── across the orchestrator ─────────────────────────────────────────────────

class Recording(StubReasoner):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.given = []

    def think(self, memory, coordinate):
        self.given.append(list(memory))
        return super().think(memory, coordinate)


def lived():
    reasoner = Recording(settling=0.6)
    orchestrator = Orchestrator(reasoner=reasoner, rng=np.random.default_rng(5))
    orchestrator.run_genesis(max_iterations=8)
    for sentence in ("the gate was left open again", "nobody mended the fence"):
        orchestrator.take_turn(sentence, 0.3)
    for _ in range(40):
        if orchestrator.escalate_silence():
            break
    for _ in range(3):
        orchestrator.idle_tick()
    return orchestrator, reasoner


def test_a_thought_is_handed_only_her_own_lines():
    orchestrator, reasoner = lived()
    lead = {item.content for item in orchestrator.substrate.items if not item.origin.hers}
    assert lead and len(reasoner.given) > 8
    for memory in reasoner.given:
        assert all(turn.hers for turn in memory)
        assert not lead & {turn.text for turn in memory}


def test_her_lines_are_handed_over_in_the_order_she_wrote_them():
    orchestrator, reasoner = lived()
    written = {item.content: item.sequence for item in orchestrator.substrate.items}
    several = [memory for memory in reasoner.given if len(memory) >= 3]
    assert several, "the fixture must hand some thought at least three lines"
    for memory in reasoner.given:
        order = [written[turn.text] for turn in memory]
        assert order == sorted(order)


def test_her_own_replies_are_part_of_her_stream():
    """Her replies are her own text too; they are how what the lead said reaches her thinking
    as words. (My reading of "her own text" — flagged for the lead in the register.)"""
    orchestrator, reasoner = lived()
    from nyrel.substrate.items import Origin

    replies = {i.content for i in orchestrator.substrate.items if i.origin is Origin.EAL_CONVERSATIONAL}
    assert replies and any(replies & {turn.text for turn in memory} for memory in reasoner.given)
