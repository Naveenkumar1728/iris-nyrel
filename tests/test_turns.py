"""R2/R3 at the backend: her prompts are role turns and nothing else, and the cache stays honest.

No model. `test_prompt_cache.FakeLlama` records the vector every cached position was computed
under, so "nothing in the prompt carries a vector" is directly observable, as is reuse.
"""

from types import SimpleNamespace

import pytest

from nyrel.emotion.pad import PADCoordinate
from nyrel.llm.steering import ControlVectors
from test_prompt_cache import build

FIRST = PADCoordinate(0.6, 0.2, -0.3)
SECOND = PADCoordinate(-0.6, -0.2, 0.3)
OPENER = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def template(messages):
    """The Qwen3 template, reduced to its turn structure — and like the real one, it cannot
    render an empty conversation (it indexes messages[0])."""
    if not messages:
        raise IndexError("list object has no element 0")
    body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return SimpleNamespace(prompt=body + OPENER, added_special=True)


@pytest.fixture(scope="module")
def vectors():
    return ControlVectors()


def backend_for(vectors):
    backend, llama = build(vectors)
    backend._formatter = lambda messages: template(messages)
    return backend, llama


CONVERSATION = [("user", "How was your day?"), ("assistant", "Quiet."), ("user", "Why quiet?")]


def test_turns_render_in_order_with_nothing_added(vectors):
    backend, _ = backend_for(vectors)
    rendered = backend.render_turns(CONVERSATION)
    assert rendered == template([{"role": r, "content": t} for r, t in CONVERSATION]).prompt
    assert "/no_think" not in rendered


@pytest.mark.parametrize("bad", [[("system", "be nice")], [("narrator", "x")], [("user", 3)]])
def test_an_unknown_role_or_a_non_string_turn_is_refused(vectors, bad):
    backend, _ = backend_for(vectors)
    with pytest.raises((ValueError, TypeError)):
        backend.render_turns(bad)


def test_an_empty_conversation_opens_her_turn_as_the_template_does(vectors):
    """No hand-written markup: the opener is cut from the template's own rendering, and the
    placeholder used to find it never reaches the prompt."""
    backend, _ = backend_for(vectors)
    opened = backend.render_turns([])
    assert opened == OPENER
    assert "opener-probe" not in opened


def test_the_prompt_is_unsteered_and_only_her_new_words_carry_the_vector(vectors):
    backend, llama = backend_for(vectors)
    prompt_tokens = len(backend.render_turns(CONVERSATION).encode("utf-8"))
    backend.generate_turns(CONVERSATION, 0.7, coordinate=FIRST)
    carried = llama.carried[: llama.n_tokens]
    assert all(v is None for v in carried[: prompt_tokens - 1]), "a prompt position carried a vector"
    assert all(v is not None for v in carried[prompt_tokens - 1:]), "her words were not steered"
    assert backend._applied is None, "the vector was left installed"


def test_the_history_is_reused_across_turns_under_a_new_coordinate(vectors):
    """The point of an unsteered prompt: the next reply re-reads only what is new."""
    backend, llama = backend_for(vectors)
    first_reply = backend.generate_turns(CONVERSATION[:1], 0.7, coordinate=FIRST)
    evals_before = len(llama.evals)
    backend.generate_turns(CONVERSATION[:1] + [("assistant", first_reply), ("user", "And then?")],
                           0.7, coordinate=SECOND)
    first_new_eval = llama.evals[evals_before]
    assert first_new_eval[0] > 0, "nothing was reused: the whole history was re-read"
    history = len(backend.render_turns(CONVERSATION[:1]).encode("utf-8")) - len(OPENER.encode())
    assert first_new_eval[0] >= history - 1


def test_an_empty_start_still_steers_her_first_words(vectors):
    backend, llama = backend_for(vectors)
    backend.generate_turns([], 0.7, coordinate=FIRST)
    opener_tokens = len(OPENER.encode("utf-8"))
    assert all(v is None for v in llama.carried[: opener_tokens - 1])
    assert llama.carried[llama.n_tokens - 1] is not None
