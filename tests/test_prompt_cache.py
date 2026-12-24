"""The prompt cache under steering (§12). No model: a fake with the library's reuse rules.

The real check is in `test_model_integration.py`. This pins the bookkeeping in
milliseconds, against llama-cpp-python 0.3.35's own prefix match — reproduced
from `Llama.generate`, llama.py lines 917-967 — plus one thing the real model
hides: every cached position records which vector it was computed under. A
reply here is a hash over every (token, vector) pair in the context, so two
replies are equal exactly when every position they attended to carried the
same vector. That is the property the cache fix exists to guarantee, made
directly observable.

Nothing at module scope needs the fix to import, so that against the pre-change
code these tests fail on their assertions rather than all erroring at import.
"""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from nyrel import config
from nyrel.emotion.pad import PADCoordinate
from nyrel.llm.llamacpp import LlamaCppBackend
from nyrel.llm.steering import ControlVectors

OPEN = "<|im_start|>user\n"
CLOSE = "<|im_end|>\n<|im_start|>assistant\n"
FIRST = PADCoordinate(0.6, 0.2, -0.3)
SECOND = PADCoordinate(-0.6, -0.2, 0.3)
PROMPT = "Describe a quiet room in three sentences."
PROMPT_HEAD = len("Describe a quiet room")


class Aborted(Exception):
    """Stands in for a generation cut off part-way, as a barge-in will."""


def render(messages):
    """The chat template, reduced to what matters here: text around the content."""
    return SimpleNamespace(prompt=OPEN + messages[0]["content"] + CLOSE,
                           added_special=True)


def _common(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class FakeLlama:
    """One token per byte, and a record of the vector behind every position."""

    _is_recurrent = False
    _is_hybrid = False

    def n_ctx(self):
        """A window no test reaches, as the real model's `n_ctx()` (the edge fix reads it)."""
        return 10 ** 6

    def __init__(self, formatter=render):
        self.formatter = formatter
        self.ctx = object()
        self.input_ids = []
        self.carried = []
        self.n_tokens = 0
        self.current = None
        self.evals = []            # (first position, token count, vector)
        self.abort = False

    @property
    def _input_ids(self):
        return self.input_ids[: self.n_tokens]

    def tokenize(self, text, add_bos=True, special=False):
        return list(text)

    def reset(self):
        self.n_tokens = 0

    def eval(self, tokens):
        tokens = list(tokens)
        del self.input_ids[self.n_tokens:]
        del self.carried[self.n_tokens:]
        self.evals.append((self.n_tokens, len(tokens), self.current))
        self.input_ids.extend(tokens)
        self.carried.extend([self.current] * len(tokens))
        self.n_tokens += len(tokens)

    def create_chat_completion(self, messages, **_):
        rendered = self.formatter(messages)
        reply = self._complete(self.tokenize(rendered.prompt.encode("utf-8")))
        return {"choices": [{"message": {"content": reply}}]}

    def create_completion(self, prompt, **_):
        """The token-list path `generate_turns` uses: no rendering, same reuse rules."""
        return {"choices": [{"text": self._complete(list(prompt))}]}

    def _complete(self, tokens):
        # `Llama.generate`'s prefix match, as the library does it.
        reset = True
        if self.n_tokens > 0:
            longest = _common(self._input_ids, tokens)
            consumed = longest == len(tokens)
            assert not (consumed and self.n_tokens == len(tokens)), (
                "reached the exact-hit branch, which samples from stale logits"
            )
            reuse = longest - 1 if consumed else longest
            if reuse > 0:
                reset = False
                tokens = tokens[reuse:]
                self.n_tokens = reuse
        if reset:
            self.reset()
        self.eval(tokens)
        if self.abort:
            raise Aborted("cut off after the prompt")
        state = list(zip(self._input_ids, self.carried[: self.n_tokens]))
        reply = hashlib.sha256(repr(state).encode()).hexdigest()[:12]
        for byte in reply.encode():
            self.eval([byte])      # the reply is cached too, under the same vector
        return reply


class FakeCvec:
    """`llama_set_adapter_cvec`, recording each call; tags the context's vector."""

    def __init__(self, llama, clear_code=0):
        self.llama = llama
        self.clear_code = clear_code
        self.calls = []

    def __call__(self, ctx, data, size, n_embd, il_start, il_end):
        if data is None:
            self.calls.append(None)
            if self.clear_code:
                return self.clear_code       # refused: the vector stays installed
            self.llama.current = None
            return 0
        array = np.ctypeslib.as_array(data, shape=(size.value,))
        self.llama.current = hashlib.sha256(array.tobytes()).hexdigest()[:8]
        self.calls.append(self.llama.current)
        return 0


@pytest.fixture(scope="module")
def vectors():
    return ControlVectors()


def build(vectors, formatter=render, clear_code=0, llama_type=None):
    """A real `LlamaCppBackend` around the fake, without loading any weights.

    `llama_type` lets another test wrap a FakeLlama subclass that records more.
    """
    llama = (llama_type or FakeLlama)(formatter)
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._llama = llama
    backend._formatter = render
    backend._set_cvec_fn = FakeCvec(llama, clear_code)
    backend._n_embd, backend._n_layer = vectors.n_embd, vectors.rows + 1
    backend._vectors = vectors
    backend._applied = None
    backend._clean = 0
    import threading
    backend._abort_requested = threading.Event()   # built by __init__, which this bypasses
    return backend, llama


def tokens_in(text):
    return len(text.encode("utf-8"))


# ── The ruling's check: reuse is legitimate ─────────────────────────────────

def turns_template(messages):
    """The Qwen3 template reduced to its turn structure, as `test_turns` uses it."""
    body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return SimpleNamespace(prompt=body + "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                           added_special=True)


def test_a_reply_reusing_the_cached_history_under_a_new_coordinate_equals_a_fresh_one(vectors):
    """The legitimacy check, on her path since the revision (R3).

    Replaces the pre-revision test of the same property through `OllamaReasoner`'s fixed
    heads, which R2 removed. Now the whole prompt is evaluated with no vector, so history
    cached during one reply is reused during the next, under a different coordinate. The
    fake's reply hashes every (token, vector) pair it attended to, so equal replies mean no
    reused position carried the earlier reply's vector.
    """
    history = [("user", "It rained all day and nothing got done.")]
    backend, llama = build(vectors)
    backend._formatter = turns_template
    first = backend.generate_turns(history, 0.7, coordinate=FIRST)
    later = history + [("assistant", first), ("user", "Why was that?")]
    evals_before = len(llama.evals)
    reused = backend.generate_turns(later, 0.7, coordinate=SECOND)
    reused_from = llama.evals[evals_before][0]

    fresh_backend, _ = build(vectors)
    fresh_backend._formatter = turns_template
    fresh = fresh_backend.generate_turns(later, 0.7, coordinate=SECOND)

    assert reused == fresh, "a reused position carried the first reply's vector into the second"
    # And reuse really happened: a fix that emptied the cache every call would pass the line above.
    assert reused_from >= tokens_in(turns_template(
        [{"role": "user", "content": history[0][1]}]).prompt) - tokens_in(
        "<|im_start|>assistant\n<think>\n\n</think>\n\n") + tokens_in("<|im_start|>assistant\n")


def test_an_unsteered_call_after_a_steered_one_reuses_no_steered_position(vectors):
    backend, _ = build(vectors)
    backend.generate(PROMPT, 0.0, FIRST)
    after = backend.generate(PROMPT, 0.0)
    fresh, _ = build(vectors)
    assert after == fresh.generate(PROMPT, 0.0), (
        "an unsteered call attended to positions computed under a vector"
    )


def test_the_head_is_evaluated_unsteered_and_everything_after_it_steered(vectors):
    backend, llama = build(vectors)
    backend.generate(PROMPT, 0.0, FIRST, head=PROMPT_HEAD)
    boundary = tokens_in(OPEN + PROMPT[:PROMPT_HEAD])

    (start, length, vector), *rest = llama.evals
    assert (start, length, vector) == (0, boundary, None)
    steered = rest[0][2]
    assert steered is not None and rest[0][0] == boundary
    assert all(v == steered for _, _, v in rest), "generation left the vector"
    assert llama.carried[:boundary] == [None] * boundary
    assert llama.current is None and backend._applied is None


# ── Aborts and failures ─────────────────────────────────────────────────────

@pytest.mark.parametrize("head", [None, PROMPT_HEAD], ids=["no-head", "head"])
def test_an_aborted_generation_clears_the_vector_and_leaves_nothing_steered_to_reuse(
    vectors, head
):
    kwargs = {} if head is None else {"head": head}
    backend, llama = build(vectors)
    llama.abort = True
    with pytest.raises(Aborted):
        backend.generate(PROMPT, 0.0, FIRST, **kwargs)
    llama.abort = False

    assert backend._set_cvec_fn.calls[-1] is None, "no clear after the abort"
    assert llama.current is None and backend._applied is None

    steered_after = backend.generate(PROMPT, 0.0, SECOND, **kwargs)
    unsteered_after = backend.generate(PROMPT, 0.0)
    fresh, _ = build(vectors)
    assert steered_after == fresh.generate(PROMPT, 0.0, SECOND, **kwargs)
    fresh, _ = build(vectors)
    assert unsteered_after == fresh.generate(PROMPT, 0.0)


def test_a_failed_clear_is_loud_and_blocks_every_later_call(vectors):
    backend, _ = build(vectors, clear_code=1)
    with pytest.raises(RuntimeError, match="refused to clear"):
        backend.generate(PROMPT, 0.0, FIRST)
    with pytest.raises(RuntimeError, match="still installed"):
        backend.generate(PROMPT, 0.0)


def test_a_rendering_the_model_did_not_evaluate_is_refused(vectors):
    """If the handler renders differently from the backend, the library's prefix
    match stops short of the head and re-evaluates part of it under the vector.
    Nothing fails on its own, so the backend has to look."""
    def other(messages):
        return SimpleNamespace(prompt=OPEN + " " + messages[0]["content"] + CLOSE,
                               added_special=True)

    backend, llama = build(vectors, formatter=other)
    with pytest.raises(RuntimeError, match="not the prompt the head boundary"):
        backend.generate(PROMPT, 0.0, FIRST, head=PROMPT_HEAD)
    assert llama.current is None and backend._applied is None


def test_a_model_whose_cache_cannot_be_truncated_is_refused():
    from nyrel.llm.llamacpp import require_prefix_truncation

    require_prefix_truncation(SimpleNamespace(_is_recurrent=False, _is_hybrid=False))
    for recurrent, hybrid in ((True, False), (False, True)):
        with pytest.raises(RuntimeError, match="cannot be truncated"):
            require_prefix_truncation(
                SimpleNamespace(_is_recurrent=recurrent, _is_hybrid=hybrid)
            )


# ── The contract at the seam ────────────────────────────────────────────────

@pytest.mark.parametrize("head", [-1, len(PROMPT) + 1, 2.5, True, "10"])
def test_a_head_that_does_not_mark_a_prefix_is_refused_by_both_backends(
    vectors, head, monkeypatch
):
    backend, llama = build(vectors)
    with pytest.raises(ValueError):
        backend.generate(PROMPT, 0.0, FIRST, head=head)
    assert llama.evals == [], "evaluated something before refusing"

    from nyrel.llm import ollama
    monkeypatch.setattr(ollama, "_post",
                        lambda *args: pytest.fail("posted a refused call"))
    with pytest.raises(ValueError):
        ollama.OllamaBackend(announce=False).generate(PROMPT, 0.0, FIRST, head=head)


@pytest.mark.parametrize("head", [0, len(PROMPT)])
def test_the_end_values_of_a_head_are_accepted(vectors, head):
    backend, llama = build(vectors)
    backend.generate(PROMPT, 0.0, FIRST, head=head)
    boundary = tokens_in(OPEN + PROMPT[:head]) if head else 0
    assert llama.carried[:boundary] == [None] * boundary
    assert all(v is not None for v in llama.carried[boundary:])


def test_ollama_sends_the_same_payload_with_or_without_a_head(monkeypatch):
    from nyrel.llm import ollama

    sent = []
    monkeypatch.setattr(ollama, "_post",
                        lambda prompt, temperature, timeout: sent.append(
                            (prompt, temperature, timeout)) or "reply")
    backend = ollama.OllamaBackend(announce=False)
    backend.generate(PROMPT, 0.7)
    backend.generate(PROMPT, 0.7, FIRST, head=PROMPT_HEAD)
    assert sent[0] == sent[1]


# (Removed by the revision: `test_the_reasoner_marks_each_steered_prompts_static_head`
# pinned the old frames' fixed heads — RESPOND_HEAD, REFLECT_HEAD — and the narrated
# coordinate starting at each head's boundary. R2 removed the frames and R7 the narrated
# coordinate, so there is no head left to mark. What replaced it on her path:
# `test_turns.py` (no prompt position carries a vector) and `test_turn_reasoner.py` (only
# the turns reach the model).)


# ── A guard, not a test of the fix ──────────────────────────────────────────

def test_an_unsteered_call_still_reuses_its_clean_prefix(vectors):
    """Passes against the pre-change code too, by design: it asserts that the
    fix did not cost unsteered calls the reuse they already had."""
    backend, llama = build(vectors)
    backend.generate(PROMPT, 0.0)
    second_call = len(llama.evals)
    backend.generate(PROMPT, 0.0)
    whole = tokens_in(OPEN + PROMPT + config.LLAMACPP_NO_THINK + CLOSE)
    assert llama.evals[second_call][0] == whole - 1
