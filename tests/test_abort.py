"""Abort through the real `LlamaCppBackend.generate`, around the prompt-cache fake. No model.

The fake cuts a generation off the way llama_decode does when the abort callback fires: by
raising from inside the completion call. What is checked is what the backend does with that --
`GenerationAborted` only when an abort was actually requested, the control vector cleared every
time, and nothing relabelled that was not an abort.
"""

import pytest

from nyrel.llm.backend import GenerationAborted
from tests.test_prompt_cache import FIRST, PROMPT, PROMPT_HEAD, Aborted, build, vectors  # noqa: F401


def cut_off_after_requesting(backend, llama):
    original = llama.create_chat_completion

    def completion(messages, **kwargs):
        backend.abort()               # the audio thread asks, mid-generation
        llama.abort = True            # and llama.cpp stops the decode
        return original(messages, **kwargs)
    llama.create_chat_completion = completion


def test_a_generation_asked_to_start_while_an_abort_is_requested_refuses(vectors):
    backend, llama = build(vectors)
    backend.abort()
    with pytest.raises(GenerationAborted):
        backend.generate(PROMPT, 0.0, coordinate=FIRST, head=PROMPT_HEAD)
    assert llama.evals == []
    assert backend._applied is None


def test_an_abort_mid_generation_raises_generation_aborted_and_clears_the_vector(vectors):
    backend, llama = build(vectors)
    cut_off_after_requesting(backend, llama)
    with pytest.raises(GenerationAborted):
        backend.generate(PROMPT, 0.0, coordinate=FIRST, head=PROMPT_HEAD)
    assert backend._applied is None
    assert backend._set_cvec_fn.calls[-1] is None           # the last call to the cvec API cleared it
    assert llama.current is None


def test_a_failure_without_an_abort_request_is_not_relabelled(vectors):
    backend, llama = build(vectors)
    llama.abort = True
    with pytest.raises(Aborted):
        backend.generate(PROMPT, 0.0, coordinate=FIRST, head=PROMPT_HEAD)
    assert backend._applied is None


def test_once_the_request_is_withdrawn_generation_proceeds(vectors):
    backend, _ = build(vectors)
    backend.abort()
    backend.clear_abort()
    assert backend.generate(PROMPT, 0.0, coordinate=FIRST, head=PROMPT_HEAD)
