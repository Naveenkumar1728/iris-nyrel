"""The transport seam beneath the reasoner (§4, §12).

`Reasoner` is the seam the *runtime* depends on: prompts in, `Summary` or
`Reasoned` out. This is the seam beneath it — everything about *how* a prompt
reaches a model and how the reply comes back, with none of the prompt
construction and none of the validation. Splitting them means a backend change
touches no prompt and no call site.

**What Ollama is silently supplying today, which a future backend must
reproduce.** Our payload sets only `model`, `prompt`, `think`, `stream` and
`options.temperature`. Everything below arrives from Ollama's own Modelfile
template and params blob, and none of it is visible at the call site:

1. **The ChatML template wrapper** — `<|im_start|>user … <|im_end|>` and the
   `<|im_start|>assistant` opener. Measured: the same prompt costs **23**
   prompt tokens templated and **7** with `raw: true`, a delta of **16 tokens**
   that Ollama adds and a raw completion call would not.
2. **`/no_think` injected into the last user message when `think` is false.**
   This IS the `LLM_THINK=False` mechanism: a string appended inside the
   template, *not* a sampler flag. A backend that does not reproduce it gets
   Qwen3's `<think>` blocks back — and `parse_emission` takes the LAST JSON
   object in a reply, so braces inside a think block can be lifted as the
   coordinate. That failure produces a well-formed coordinate from the wrong
   text, which is worse than an error.
3. **`repeat_penalty: 1`**
4. **`stop: ["<|im_start|>", "<|im_end|>"]`** — without it generation runs to
   the prediction limit rather than to the end of the turn.
5. **`top_k: 20`**
6. **`top_p: 0.95`**

Items 3-6 come from the model's params blob and are pure silent-change risks:
they alter the sampling distribution with no error anywhere. Every measurement
in §18 taken through this seam — genesis converging at 7 iterations, the
emission-rejection rate, the display's 16.4% cost — was measured under those
values, and none of it transfers to a backend that omits them.

**The interface is deliberately narrow.** One method, taking only what actually
varies per call: the prompt, its temperature, the coordinate to steer from, and
where the prompt's static head ends. Timeout, model name, endpoint and every
sampler default belong to the implementation, because they are what differs
between backends; the reasoner has no business knowing any of them.
"""

from __future__ import annotations

from typing import Protocol


def check_head(prompt: str, head: int | None) -> None:
    """Refuse a head that does not mark a prefix of `prompt`.

    Shared so both backends validate it the same way, whether or not the value
    changes anything they do. A head outside the prompt is a caller's mistake,
    and a backend that honoured the contract only when it mattered would hide
    that mistake on the backend where it happens not to matter.
    """
    if head is None:
        return
    if isinstance(head, bool) or not isinstance(head, int):
        raise ValueError(f"head must be a character count or None, got {head!r}")
    if not 0 <= head <= len(prompt):
        raise ValueError(
            f"head {head} does not mark a prefix of a {len(prompt)}-character "
            f"prompt — refused rather than clamped, because a clamped boundary "
            f"would put the vector on text the caller said must not carry it"
        )


class GenerationAborted(RuntimeError):
    """A generation stopped by `Backend.abort()` before it finished.

    Distinct from every other failure on purpose: a barge-in is not an error, and a caller
    must be able to tell "the user interrupted" from "the model broke" without parsing text.
    """


class Backend(Protocol):
    """Turns a prompt into text, optionally steered by an emotional coordinate."""

    steers: bool
    """Whether this backend applies `coordinate` or ignores it.

    **Declared on the protocol so the difference is discoverable rather than
    discovered.** Only the in-process backend can install a control vector; the
    HTTP one has no access to the model's activations. A backend that quietly
    accepted a coordinate and dropped it would be §18.101's failure exactly — a
    behavioural divergence between backends with nothing to notice — so a
    backend that cannot steer says so at construction, once and loudly, and
    exposes it here for anything that needs to branch on capability rather than
    on a guess.
    """

    traces: bool
    """Whether this backend records the model's per-token confidence while generating.

    Declared for the same reason as `steers`. The voice layer varies delivery within
    an utterance from that confidence (`nyrel.llm.confidence`); a backend that cannot
    read it produces speech with no within-utterance variation, and says so at
    construction rather than leaving the flatter delivery to be discovered.
    """

    last_trace: object | None
    """The `GenerationTrace` of the most recent `generate`, or None: when the backend
    does not trace, or when a trace did not match its reply and was refused."""

    aborts: bool
    """Whether `abort()` can stop a generation already in progress.

    Barge-in (§16 Direction B) needs a generation stopped from the audio thread while the
    model is mid-computation. The in-process backend can do that through llama.cpp's own
    abort callback; the HTTP one cannot, and says so at construction.
    """

    def abort(self) -> None:
        """Request that generation stop, from any thread; the generation raises `GenerationAborted`.

        The request stays set until `clear_abort()`: a generation in progress stops, and a
        generation asked to start while it is set refuses. It is NOT cleared per generation,
        because one job (a turn) makes several, and an abort arriving between them must still
        take effect. The single LLM worker clears it as each job starts.
        """
        ...

    def clear_abort(self) -> None:
        """Withdraw any abort request. Called by the worker as a new job starts."""
        ...

    def generate(
        self,
        prompt: str,
        temperature: float,
        coordinate: object | None = None,
        head: int | None = None,
    ) -> str:
        """Return the model's reply as text.

        `coordinate` is the emotional state this generation should be steered
        from — a `PADCoordinate`, or None where there is no state to steer from.
        It is typed loosely here on purpose: this module is the transport seam
        and deliberately imports nothing from the emotion layer.

        **Applied per generation, never per context.** The three reasoner
        methods read different coordinates — `reflect` runs Micro-AI #3 from the
        self-referential coordinate, `respond` runs Micro-AI #2 from the applied
        conversational one, and `summarize` is P-Cortex and has no emotional
        state at all — so a vector installed once on the context would steer one
        instance's generation with another instance's state.

        **`head` is a contract, not a hint: `prompt[:head]` must be evaluated
        with no control vector installed.** It marks the prompt's static
        instruction head — text that depends on no state at all — and None
        means the caller declares none.

        The reason is the prompt cache. An in-process backend reuses the
        longest token prefix it already holds, and a cached position keeps the
        vector of the call that computed it. Measured through the real call
        sequence, consecutive `reflect()` calls — genesis passes and idle ticks
        — each reused 115 positions computed under a *different* coordinate, so
        one pass's emotional state leaked into the next. Evaluating the head
        with no vector makes its cached positions independent of any
        coordinate, which is what makes reusing them legitimate rather than
        stale: a head-reusing call at a new coordinate was measured
        byte-identical to the same call made from an empty cache.

        **A backend that steers and cannot honour this must refuse, never
        ignore it.** One that never steers honours it vacuously — it applies no
        vector anywhere, so the head is unsteered by construction — and says so
        in its own `generate`, rather than leaving it to be inferred.

        Returns the raw reply. Validation belongs at the seam above, where the
        mistake is still legible (§17, §18.24) — an implementation that repaired
        or filtered a reply here would be coercing at exactly the point the
        project forbids it.
        """
        ...
