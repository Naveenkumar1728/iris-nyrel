"""Tier two: the same properties, against the real model (§12, §18).

Deliberately *alongside* the stub tests rather than replacing them. The stub
tier is fast, deterministic regression coverage; this tier is slow,
nondeterministic integration coverage. Trading one for the other would swap
reliable coverage for unreliable coverage — what is wanted is both.

Why this tier has to exist at all: the stub differs from the model in three ways
that turned out to matter. It always moves the coordinate, it returns the
coordinate it was handed, and its text is templated. Every one of those masked a
real defect at some point — the zero-weight genesis write, the inert learned
successor, and the coordinate-narration confound. A property verified only
against the stub is verified against a reasoner that cannot fail in the ways the
model does.

Skipped when Ollama is not serving, so the ordinary suite stays runnable.

**Revised 2026-09-29.** Her reasoner is `TurnReasoner` over role turns (R1, R2, R3, R7): no
summariser, no frame text, no emitted coordinate. She is built on the steered backend only
(R10), so the conversational fixtures here need `NYREL_LLM_BACKEND=llamacpp`; under Ollama
`TurnReasoner` refuses the backend and those tests are skipped rather than run unsteered.
"""

import json
import os
import urllib.error
import urllib.request

import numpy as np
import pytest

from nyrel import config
from nyrel.llm import select_backend
from nyrel.llm.turns import TurnReasoner
from nyrel.runtime.machine import State
from nyrel.runtime.orchestrator import Orchestrator


_BACKEND = None


def backend():
    """One backend for the whole module.

    llama.cpp loads multi-gigabyte weights on construction, so building one per
    fixture would load the model three times.
    """
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = select_backend()
    return _BACKEND


def model_available() -> bool:
    """Can this tier run at all, for whichever backend is selected?

    The question differs by backend: llama.cpp needs the weights on disk and no
    server, Ollama needs a server and does not care about the path. Asking
    Ollama's question of llama.cpp would skip the tier whenever no server
    happened to be running, which has nothing to do with whether it can run.
    """
    if config.LLM_BACKEND == "llamacpp":
        return os.path.exists(config.LLAMACPP_MODEL_PATH)
    try:
        with urllib.request.urlopen(
            "http://localhost:11434/api/tags", timeout=3
        ) as response:
            tags = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, OSError):
        return False
    return any(
        model.get("name", "").startswith(config.LLM_MODEL.split(":")[0])
        for model in tags.get("models", [])
    )


# Two gates, and they answer different questions. The marker is *whether the
# caller asked for this tier* — see `conftest.py`; without it the tier is
# skipped even with a server running, so suite runtime and coverage do not
# depend on ambient state. The skipif is *whether it can run at all*, checked
# only once the caller has opted in.
steered = pytest.mark.skipif(
    config.LLM_BACKEND != "llamacpp",
    reason="she is built on the steered backend only (R10)",
)

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(
        not model_available(),
        reason="the selected LLM_BACKEND cannot run here",
    ),
]


@pytest.fixture(scope="module")
def conversed():
    """One instance taken through several real turns. Shared: each turn costs
    one model call (two before R1 removed the summariser)."""
    if config.LLM_BACKEND != "llamacpp":
        pytest.skip("she is built on the steered backend only (R10)")
    orchestrator = Orchestrator(
        reasoner=TurnReasoner(backend()), rng=np.random.default_rng(7),
        content_encoder=backend().content_encoder,          # as production builds her (D1)
    )
    results = [
        orchestrator.take_turn(text, 0.3 + index * 0.05)
        for index, text in enumerate([
            "I have been wondering whether you remember me.",
            "It rained all day and nothing got done.",
            "Someone said something unkind about you.",
            "There is good news, finally.",
            "Nothing much is happening right now.",
        ])
    ]
    return orchestrator, results


def test_a_real_turn_writes_both_sides(conversed):
    orchestrator, results = conversed
    assert len(orchestrator.substrate) == 2 * len(results)
    assert len(orchestrator.log) == len(results)
    assert orchestrator.state is State.ACTIVE


def test_prediction_error_is_nonzero_across_real_turns(conversed):
    # Before R7 this asserted the model's own emitted coordinate differed from the
    # prediction. Nothing is emitted now; the coordinate a turn lands on is EAL's
    # decision from what was heard, and the prediction is still scored against it.
    _, results = conversed
    errors = [r.reward.error for r in results if r.reward is not None]
    assert errors
    assert all(error > 0.0 for error in errors)


def test_the_learned_successor_actually_contributes(conversed):
    # §18.32's regression. learned_weight was 0.000 on every turn while credit
    # went only to freshly written items, so the prediction was pure persistence
    # and §11's central mechanism had never fired.
    _, results = conversed
    weights = [r.reward.learned_weight for r in results if r.reward is not None]
    assert weights
    assert max(weights) > 0.0


def test_novelty_share_falls_as_material_accumulates(conversed):
    # Continuous, and it moves in the right direction: the more there is to
    # match against, the less of a turn is genuinely new.
    _, results = conversed
    shares = [r.applied.novelty_share for r in results]
    assert all(0.0 <= share <= 1.0 for share in shares)
    assert shares[-1] < shares[0]


def test_every_stored_coordinate_is_inside_the_range(conversed):
    orchestrator, _ = conversed
    for item in orchestrator.substrate.items:
        for axis in item.pad.to_array():
            assert -1.0 <= axis <= 1.0


THOUGHT_CAP = 160
"""HARNESS ONLY. A line of thought ends at her own newline, and production sets no length
cap (as for a reply); in the pilot half the lines from a bare start had no newline within
120 tokens. Bounded here so the tier's runtime is."""


@steered
def test_genesis_converges_against_the_real_model(monkeypatch):
    # Slow, not unbounded: measured at 22 iterations. Generous cap so a somewhat
    # longer run is not a failure — the point is that it terminates.
    monkeypatch.setattr(config, "LLAMACPP_MAX_TOKENS", THOUGHT_CAP)
    orchestrator = Orchestrator(
        reasoner=TurnReasoner(backend()), rng=np.random.default_rng(11),
        content_encoder=backend().content_encoder,
    )
    outcome = orchestrator.run_genesis(max_iterations=48)
    assert outcome.converged
    assert outcome.iterations < 48
    assert orchestrator.state is State.IDLE


@steered
def test_genesis_writes_land_at_high_self_referentiality_against_the_model(monkeypatch):
    # Passed against the stub while the model was giving 0.0000 — the exact case
    # that motivated this tier.
    monkeypatch.setattr(config, "LLAMACPP_MAX_TOKENS", THOUGHT_CAP)
    orchestrator = Orchestrator(
        reasoner=TurnReasoner(backend()), rng=np.random.default_rng(23),
        content_encoder=backend().content_encoder,
    )
    orchestrator.run_genesis(max_iterations=8)
    weights = [item.self_referentiality for item in orchestrator.substrate.items]
    assert weights
    assert max(weights) > 0.9
    assert min(weights) > 0.05


@steered
def test_a_real_thought_is_one_line_continuing_a_stream_with_no_role_marker(monkeypatch):
    """Thinking as one continuous stream (B1, ruled for production 2026-10-13), against the
    model: what she is given is her own lines and no marker; what she writes is one line."""
    monkeypatch.setattr(config, "LLAMACPP_MAX_TOKENS", THOUGHT_CAP)
    stream_backend = backend()
    assert stream_backend.render_stream([]) == "<|endoftext|>"       # the model's own first token, alone
    given = []
    real = stream_backend.generate_stream

    def recording(lines, temperature, coordinate=None):
        given.append(stream_backend.render_stream(lines))
        return real(lines, temperature, coordinate=coordinate)

    monkeypatch.setattr(stream_backend, "generate_stream", recording)
    orchestrator = Orchestrator(
        reasoner=TurnReasoner(stream_backend), rng=np.random.default_rng(31),
        content_encoder=stream_backend.content_encoder,
    )
    from nyrel.llm.emission import EmissionError
    from nyrel.qc.log import StateTag

    thoughts = []
    for _ in range(4):
        opening = orchestrator.substrate.snapshot()
        try:
            thoughts.append(orchestrator._think(
                orchestrator._surface(orchestrator._relevance()), opening, "genesis").text)
        except EmissionError:
            continue
        orchestrator._close_turn(opening, StateTag.GENESIS_ITERATION)
    assert thoughts, "every thought was refused"
    assert all(thought.strip() and "\n" not in thought for thought in thoughts)
    assert given[0] == "<|endoftext|>"
    for rendered in given[1:]:
        assert "<|im_start|>" not in rendered and "<|im_end|>" not in rendered
        assert "<think>" not in rendered and "<|endoftext|>" not in rendered
        assert rendered.endswith("\n")
        assert set(rendered.split("\n")) <= set(thoughts) | {""}   # her own lines and nothing else
    assert stream_backend._applied is None


@steered
def test_a_stream_reusing_call_is_identical_to_the_same_call_made_fresh(monkeypatch):
    """The cache-legitimacy check on the stream path: a second thought that reuses the cached
    stream under a new coordinate equals the same thought made from an empty cache. Greedy."""
    from nyrel.emotion.pad import PADCoordinate

    monkeypatch.setattr(config, "LLAMACPP_MAX_TOKENS", 40)
    stream_backend = backend()
    llama = stream_backend._llama
    lines = ["The rain has not stopped since morning and the gutters are full."]
    llama.reset()
    stream_backend._clean = 0
    first = stream_backend.generate_stream(lines, 0.0, PADCoordinate(0.6, 0.2, -0.3))
    longer = lines + [first or "It goes on."]
    kept_before = stream_backend._clean
    reused = stream_backend.generate_stream(longer, 0.0, PADCoordinate(-0.6, -0.2, 0.3))
    llama.reset()
    stream_backend._clean = 0
    fresh = stream_backend.generate_stream(longer, 0.0, PADCoordinate(-0.6, -0.2, 0.3))
    assert kept_before > 0, "nothing was reusable, so nothing was tested"
    assert reused == fresh, "a reused position carried the first thought's vector"


# `test_an_out_of_range_emission_would_be_refused` was here: the guard on a coordinate the
# model emitted. R7 removed emitted coordinates, so the guard and its test are gone.


@steered
def test_both_sides_of_a_real_turn_are_stored_in_their_roles(conversed):
    """Step 1 of 2026-09-30, against the model: her reply is in memory, with its source."""
    from nyrel.substrate.items import Origin

    orchestrator, results = conversed
    items = orchestrator.substrate.items
    for index, result in enumerate(results):
        lead, hers = items[2 * index], items[2 * index + 1]
        assert lead.origin is Origin.LEAD and lead.amplitude is not None
        assert hers.origin is Origin.EAL_CONVERSATIONAL and hers.amplitude is None
        assert hers.content == result.response and hers.content.strip()
        assert "<think>" not in hers.content


@steered
def test_her_reaction_is_read_on_a_separate_context_and_tells_the_poles_apart():
    """Q1 against the model. The reading must (1) leave the conversation's cache exactly as
    it was — it runs on its own context — and (2) read a plainly pleasant sentence above a
    plainly unpleasant one, on the scale where the poles are +1 and -1."""
    reading_backend = backend()
    reading_backend.generate_turns([("user", "The kettle is on.")], 0.0)
    llama = reading_backend._llama
    before = (llama.n_tokens, [int(t) for t in llama._input_ids[:llama.n_tokens]])

    glad = reading_backend.read_reaction("I am delighted, everything went wonderfully well today.")
    grim = reading_backend.read_reaction("I am miserable, everything went horribly wrong today.")

    assert (llama.n_tokens, [int(t) for t in llama._input_ids[:llama.n_tokens]]) == before
    assert reading_backend._applied is None
    assert len(glad) == len(grim) == 3 and all(np.isfinite(glad)) and all(np.isfinite(grim))
    assert glad[0] > 0.0 > grim[0], f"pleasure read {glad[0]:+.2f} against {grim[0]:+.2f}"
    assert reading_backend.read_reaction("Fine") is None            # one token: nothing to pool


@steered
def test_every_turn_and_every_thought_was_read(conversed):
    orchestrator, results = conversed
    assert orchestrator.unread == 0
    for result in results:
        assert result.applied.reaction is not None


# ── Control vectors (§12, §18.117, §18.118) ─────────────────────────────────

@pytest.mark.skipif(config.LLM_BACKEND != "llamacpp",
                    reason="control vectors need the model in-process")
def test_applying_a_control_vector_is_not_a_no_op_and_clearing_restores_baseline():
    """Verification (b): the application changes generation, and the clear undoes it.

    **A no-op application is otherwise indistinguishable from success.** The
    ctypes call returns 0 either way, the buffer is well-formed either way, and
    a run that never steered would look exactly like a run that did. So the
    check is behavioural: same prompt, temperature 0 so the decode is
    deterministic, once steered and once not.

    Byte-identity after clearing is the second half of it. The control vector
    lives on the CONTEXT and persists until replaced or cleared, so a backend
    that applied one and forgot to clear would leak it into every later
    generation — including into a different Micro-AI reading a different
    coordinate.
    """
    from nyrel.emotion.pad import PADCoordinate

    steering_backend = backend()
    prompt = "Describe a quiet room in three sentences."

    baseline = steering_backend.generate(prompt, 0.0)
    repeated = steering_backend.generate(prompt, 0.0)
    assert repeated == baseline, "temperature 0 is not deterministic here"

    # A coordinate at the cube corner, which is where the map applies its
    # maximum permitted norm.
    steered = steering_backend.generate(prompt, 0.0, PADCoordinate(-1.0, -1.0, -1.0))
    assert steered != baseline, "the control vector changed nothing — a no-op"

    after = steering_backend.generate(prompt, 0.0)
    assert after == baseline, "clearing did not restore baseline byte-identically"


@pytest.mark.skipif(config.LLM_BACKEND != "llamacpp",
                    reason="per-token confidence needs the model in-process")
def test_reading_confidence_changes_nothing_generated_and_the_trace_fits_its_reply():
    """The confidence tap is a reader. Against the real model, not a double.

    `generate` always reads confidence now, so the comparison is with a raw
    llama-cpp-python call that installs no logits_processor at all, from a reset
    context on both sides (a reused prefix can change output at identical tokens).
    """
    from nyrel import config as cfg

    tracing = backend()
    prompt = "Describe a quiet room in two sentences."
    tracing._llama.reset()
    tracing._clean = 0
    reply = tracing.generate(prompt, 0.0)
    trace = tracing.last_trace

    tracing._llama.reset()
    tracing._clean = 0
    raw = tracing._llama.create_chat_completion(
        messages=[{"role": "user", "content": prompt + cfg.LLAMACPP_NO_THINK}],
        temperature=0.0, top_k=cfg.LLAMACPP_TOP_K, top_p=cfg.LLAMACPP_TOP_P,
        repeat_penalty=cfg.LLAMACPP_REPEAT_PENALTY, stop=list(cfg.LLAMACPP_STOP),
        max_tokens=cfg.LLAMACPP_MAX_TOKENS,
    )["choices"][0]["message"]["content"]
    tracing._llama.reset()
    tracing._clean = 0

    assert reply == raw, "reading confidence changed what was generated"
    assert trace is not None and trace.reply == reply
    assert "".join(trace.tokens) == reply
    assert len(trace.tokens) == len(trace.logprob_chosen) == len(trace.entropy_nats)
    assert all(lp <= 1e-9 for lp in trace.logprob_chosen)
    assert all(h >= -1e-9 for h in trace.entropy_nats)


@pytest.mark.skipif(config.LLM_BACKEND != "llamacpp",
                    reason="aborting a generation needs the model in-process")
def test_abort_from_another_thread_stops_a_steered_generation_and_clears_the_vector():
    """Barge-in's mechanism against the real model: llama.cpp's abort callback, set from a
    second thread standing in for the audio thread. Afterwards the cache must still be
    legitimate -- a generation matches the same generation from an empty cache."""
    import threading
    import time

    from nyrel.emotion.pad import PADCoordinate
    from nyrel.llm.backend import GenerationAborted

    steering = backend()
    steering._llama.reset()
    steering._clean = 0
    steering.clear_abort()
    box = {}

    def run():
        try:
            steering.generate("Write about two hundred words on a long walk by the sea.", 0.0,
                              PADCoordinate(0.3, 0.1, -0.2))
            box["outcome"] = "completed"
        except GenerationAborted:
            box["outcome"] = "aborted"
        box["ended"] = time.perf_counter()

    worker = threading.Thread(target=run)
    worker.start()
    time.sleep(4.0)                                   # past the short prompt, into generation
    requested = time.perf_counter()
    steering.abort()
    worker.join(120)
    steering.clear_abort()

    assert box["outcome"] == "aborted"
    assert box["ended"] - requested < 1.0
    assert steering._applied is None

    after = steering.generate("Name three colours.", 0.0)
    steering._llama.reset()
    steering._clean = 0
    fresh = steering.generate("Name three colours.", 0.0)
    assert after == fresh, "an abort left something behind that a later call reused"


@pytest.mark.skipif(config.LLM_BACKEND != "llamacpp",
                    reason="control vectors need the model in-process")
def test_the_buffer_shape_is_checked_against_the_loaded_model():
    """Verification (a), against the model rather than against a constant."""
    steering_backend = backend()
    assert steering_backend.steers is True
    assert steering_backend._n_layer == 36
    assert steering_backend._n_embd == 4096
    assert steering_backend._vectors.rows == steering_backend._n_layer - 1
    assert steering_backend._vectors.n_embd == steering_backend._n_embd


@pytest.mark.skipif(config.LLM_BACKEND != "llamacpp",
                    reason="control vectors need the model in-process")
def test_no_coordinate_applies_a_norm_above_the_derived_cap_against_this_model():
    import itertools

    from nyrel.emotion.pad import PADCoordinate

    vectors = backend()._vectors
    for p, a, d in itertools.product((-1.0, 0.0, 1.0), repeat=3):
        buffer = vectors.buffer(PADCoordinate(p, a, d))
        if buffer is None:
            continue
        assert np.linalg.norm(buffer, axis=1).max() <= config.CVEC_S_MAX + 1e-5


# ── The prompt cache under steering (§12) ───────────────────────────────────

@steered
def test_a_history_reusing_call_is_byte_identical_to_the_same_call_made_fresh(monkeypatch):
    """The cache-legitimacy check, through the role-turn path her prompts take.

    Two calls in a row at different coordinates over a growing conversation, as two
    turns make them; then the second one again from an empty cache. Greedy, so any
    difference is the cache and not the sampler. `generate_turns` evaluates the whole
    prompt with no vector and steers only from its last token on, so a reused
    position was never computed under a vector — which is what makes reuse legitimate.
    """
    from nyrel.emotion.pad import PADCoordinate

    steering_backend = backend()
    llama = steering_backend._llama
    first = [("user", "I finished something today that I had been avoiding for months.")]
    second = first + [("assistant", "What was it?"),
                      ("user", "A letter I owed someone.")]

    starts = []
    real_eval = llama.eval

    def recording_eval(tokens):
        starts.append(llama.n_tokens)
        return real_eval(tokens)

    monkeypatch.setattr(llama, "eval", recording_eval)
    llama.reset()
    steering_backend._clean = 0
    steering_backend.generate_turns(first, 0.0, PADCoordinate(0.6, 0.2, -0.3))
    second_call = len(starts)
    reused = steering_backend.generate_turns(second, 0.0, PADCoordinate(-0.6, -0.2, 0.3))
    reused_through = starts[second_call]
    llama.reset()
    steering_backend._clean = 0
    fresh = steering_backend.generate_turns(second, 0.0, PADCoordinate(-0.6, -0.2, 0.3))

    assert reused == fresh, (
        "the history-reusing call differs from the fresh one: a reused position "
        "carried the first call's vector"
    )
    assert reused_through > 0, "nothing was reused, so nothing was tested"


@pytest.mark.skipif(config.LLM_BACKEND != "llamacpp",
                    reason="control vectors need the model in-process")
@pytest.mark.parametrize("head", [None, "static"], ids=["no-head", "head"])
def test_an_aborted_steered_generation_clears_the_vector_and_poisons_no_later_call(
    head, monkeypatch
):
    """An abort mid-generation, as a barge-in will cause: the vector must be
    cleared, and nothing the aborted call left in the cache may reach the next.
    """
    from nyrel.emotion.pad import PADCoordinate

    steering_backend = backend()
    llama = steering_backend._llama
    prompt = "Describe a quiet room in three sentences."
    kwargs = {} if head is None else {"head": len("Describe a quiet room")}

    cleared = []
    real_fn = steering_backend._set_cvec_fn

    def recording_fn(ctx, data, *rest):
        cleared.append(data is None)
        return real_fn(ctx, data, *rest)

    monkeypatch.setattr(steering_backend, "_set_cvec_fn", recording_fn)

    class Abort(Exception):
        pass

    real_eval = llama.eval
    evals = []

    def aborting_eval(tokens):
        evals.append(len(tokens))
        if len(evals) == 3:              # past the prompt, into generation
            raise Abort
        return real_eval(tokens)

    llama.reset()
    monkeypatch.setattr(llama, "eval", aborting_eval)
    with pytest.raises(Abort):
        steering_backend.generate(prompt, 0.0, PADCoordinate(-1.0, -1.0, -1.0),
                                  **kwargs)
    monkeypatch.setattr(llama, "eval", real_eval)

    assert cleared[-1] is True, "the vector was not cleared after the abort"
    assert steering_backend._applied is None

    # Each follow-up is compared with the same call from an empty cache, and
    # evaluates in the same batches as that call, so only the cache differs.
    second = PADCoordinate(1.0, 1.0, 1.0)
    if head is None:
        after = steering_backend.generate(prompt, 0.0)
        llama.reset()
        assert after == steering_backend.generate(prompt, 0.0)
    else:
        after = steering_backend.generate(prompt, 0.0, second, **kwargs)
        llama.reset()
        assert after == steering_backend.generate(prompt, 0.0, second, **kwargs)
