"""The llama.cpp backend — in-process, and the route control vectors need (§12).

Satisfies `Backend`. Ollama stays in place and working; this is an addition, and
`config.LLM_BACKEND` selects between them.

**Everything Ollama supplied invisibly is set here explicitly.** That list is in
`nyrel.llm.backend`, and reproducing it is the whole difficulty of this swap:
none of it is visible at a call site, and omitting any of it changes behaviour
with no error. What that means concretely:

* **The chat template.** `create_chat_completion` applies the GGUF's own
  `tokenizer.chat_template`; `create_completion` does not. Confirmed present in
  this model's metadata, 4116 characters, carrying `<|im_start|>`.
* **`/no_think`, appended to the user message.** Ollama's Modelfile template
  appends `" /no_think"` to the last user turn when `think` is false.
* **A pre-filled empty think block.** Ollama's template ALSO emits
  `<think>\n\n</think>\n\n` after the assistant opener in the same condition,
  which the GGUF template produces from `enable_thinking=False`. Both are
  needed: measured, `/no_think` alone renders 19 prompt tokens against Ollama's
  23, and the missing four are exactly that block. Reproducing only the string
  would have been a silent 4-token divergence on every call.
* **`top_k=20`, `top_p=0.95`, `repeat_penalty=1.0`** from Ollama's params blob.
  `create_chat_completion` defaults to `top_k=40`, which would have changed the
  sampling distribution with nothing to notice.
* **The stop sequences.** Its default is `[]`, so without these generation runs
  past the end of the turn.

**`enable_thinking` cannot be passed through `create_chat_completion`** — that
method forwards no `**kwargs` — so the formatter is subclassed to bind it, and
the resulting handler is installed on the model. Verified: a real
`create_chat_completion` reports `prompt_tokens = 23`, matching the count
tokenised from the handler's own rendering, which is what proves the call went
through it rather than around it.

**The prompt cache is managed here, not left to the library.** llama-cpp-python
reuses the longest token prefix it already holds on every call — there is no
per-call flag — and a reused position keeps the control vector of the call that
computed it. Left alone, that leaked one generation's emotional state into the
next (see `Backend.generate`'s `head`). So this class tracks how many leading
cached positions were evaluated with no vector, lets a call reuse only those,
and evaluates a steered call's static head unsteered before installing the
vector for the rest.

**`llama_cpp` is imported lazily, inside the constructor.** Importing it at
module scope would make a multi-gigabyte native dependency load for anything
that imports `nyrel.llm`, including the stub-tier suite, which needs no model at
all.
"""

from __future__ import annotations

import re

import ctypes
from typing import Any, Sequence

import numpy as np

from nyrel import config
from nyrel.llm.backend import check_head
from nyrel.llm.steering import ControlVectors


def _common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    """How many leading tokens `a` and `b` share."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class WindowEdge:
    """THE WINDOW-EDGE FIX (ruled for production 2026-12-19; found in f5, `REPORT_2026-12-17_f5-stops`,
    explained in step 1 of 2026-12-19). A stopping criterion handed to the library's completion call.

    **The library's bug** (llama-cpp-python 0.3.35, `Llama._create_completion`): while a character
    is still incomplete (an emoji split over several byte tokens), the loop `continue`s past its
    reply-cap check. When the cap falls inside such a character, generation runs on past the cap;
    when the cap is also the window's edge, it evaluates a token one position past the window, and
    `llama_decode` returns 1 ("no room"). f5 stopped this way three times at life 7.

    **What this does:** it ends generation once the evaluated positions reach the prompt plus the
    reply cap the library itself computed, which only an overshoot can reach (on the ordinary path
    the cap ends the loop one evaluation earlier). The reply is then exactly the cap's tokens, as
    f5's in-memory patch gave, and nothing is evaluated past the window. It uses the library's
    public stopping hook, so the library's source is not rewritten. `fired` says it acted, so the
    caller reports the end as the cap's ("length"), not a natural stop."""

    def __init__(self, prompt_tokens: int, max_tokens: int | None, n_ctx: int) -> None:
        room = n_ctx - prompt_tokens
        cap = room if max_tokens is None or max_tokens <= 0 else max_tokens
        self.limit = prompt_tokens + min(cap, room)      # the library's own truncation rule
        self.fired = False

    def __call__(self, input_ids, logits) -> bool:
        if len(input_ids) >= self.limit:
            self.fired = True
            return True
        return False


def require_prefix_truncation(llama: Any) -> None:
    """Refuse a model whose cache cannot be cut back to a prefix.

    The head contract rests on dropping every cached position past a point and
    keeping the ones before it. Recurrent and hybrid memory cannot do that, and
    on such a model `Llama.generate` does not fail: it silently re-evaluates the
    whole prompt under whatever vector is installed, which puts the vector on
    exactly the head the contract says it must never touch. Qwen3 is neither, so
    this does not fire today; it exists so a model swap cannot break the
    contract quietly.
    """
    if llama._is_recurrent or llama._is_hybrid:
        raise RuntimeError(
            "this model's memory cannot be truncated to a prefix, so a steered "
            "call's static head cannot be kept unsteered while the rest is "
            "steered — refusing rather than steering the head"
        )


class LlamaCppBackend:
    """In-process generation through llama.cpp, matching Ollama's conditions.

    **The only backend that can steer**, because a control vector is written
    into the model's own layers and that needs the model in this process.
    """

    steers = True

    traces = True
    """Per-token confidence is read during every generation (`nyrel.llm.confidence`)."""

    # Class defaults as well as instance values, so a backend built around a test double without
    # `__init__` holds no snapshot rather than failing on a missing attribute.
    _warm_tokens: list[int] | None = None
    _warm_state = None
    last_restore: dict | None = None

    last_trace = None

    untraced = 0
    """Generations whose trace was refused (did not match the reply, or generation
    was cut off by the context). Counted, so a rising rate is visible rather than
    arriving as flatter speech with nothing to explain it."""

    reads = True
    """Her reaction to a text can be read from her activations (Q1; `nyrel.llm.reading`)."""

    _reader = None

    def read_reaction(self, text: str):
        """Q1's reading of `text`: (pleasure, arousal, dominance) in pole units, or None.

        Read on a separate context of the same weights (the same size, `LLAMACPP_N_CTX`), never on the one that holds
        the conversation, and never under a control vector — the reader's context has none.
        The reader is built on first use, so a backend that is never asked to read does not
        hold a second context."""
        if self._reader is None:
            from nyrel.llm.reading import ReactionReader

            self._reader = ReactionReader(model_path=self._model_path)
        return self._reader.read(text)

    _content_encoder = None

    @property
    def content_encoder(self):
        """The meaning encoder she runs on (D1(a)), behind the backend seam (Q4).

        `config.MEANING_ENCODER_NAME`, pinned by revision. Constructed here and loaded on
        its first use, so nothing imports `torch` until a sentence is actually encoded."""
        if self._content_encoder is None:
            from nyrel.eal.embedding import EmbeddingContentEncoder

            self._content_encoder = EmbeddingContentEncoder(
                config.MEANING_ENCODER_NAME, config.MEANING_ENCODER_REVISION)
        return self._content_encoder

    aborts = True
    """Generation stops mid-computation through llama.cpp's own abort callback, which the
    library consults between graph computations -- phase 0 measured 0.3 ms during generation
    and 33.5 ms during prompt evaluation, with the vector cleared every time."""

    def abort(self) -> None:
        """Lock-free: sets an event the abort callback reads. Safe from an audio callback."""
        self._abort_requested.set()

    def clear_abort(self) -> None:
        self._abort_requested.clear()

    _sampling_seed: int | None = None
    """None in production, always. See `reseed`."""

    def reseed(self, seed: int | None) -> None:
        """Fix the sampling seed for every call that follows. TEST HARNESSES ONLY.

        With no seed, llama-cpp-python derives each call's seed from the previous one
        (`random.Random(self._seed).randint(0, 2**32)`, llama.py:1387-1390, from a start of
        0xFFFFFFFF), so a trial's randomness depends on how many calls came before it. A
        harness that must reproduce one trial regardless of order sets its own seed here. The
        production entry point never calls this (tests/test_harness_seed.py asserts it): a
        fixed seed there would make identical situations produce identical replies. `None`
        restores the library's own chain.
        """
        if seed is not None and not 0 <= seed < 2 ** 32:
            raise ValueError(f"sampling seed must be in [0, 2**32), got {seed}; refused, not wrapped")
        self._sampling_seed = seed

    def _reraise_as_abort(self, error: BaseException) -> None:
        """Turn a failure into `GenerationAborted` when, and only when, an abort was requested.

        An aborted decode surfaces as whatever llama-cpp-python raises for a failed
        `llama_decode`. Anything raised while no abort was requested is a real failure and is
        left exactly as it was, so a broken model is never reported as an interruption.
        """
        if self._abort_requested.is_set():
            from nyrel.llm.backend import GenerationAborted

            raise GenerationAborted("generation stopped by abort()") from error

    def __init__(
        self,
        model_path: str | None = None,
        n_ctx: int | None = None,
        verbose: bool = False,
        vectors: ControlVectors | None = None,
    ) -> None:
        from llama_cpp import Llama, llama_chat_format

        path = model_path or config.LLAMACPP_MODEL_PATH
        context = n_ctx or config.LLAMACPP_N_CTX
        self._model_path = path

        class _NoThinkFormatter(llama_chat_format.Jinja2ChatFormatter):
            """Binds `enable_thinking=False` into every render.

            `create_chat_completion` forwards no template kwargs, so a caller
            cannot ask for it per call. Binding it here is what reproduces the
            pre-filled think block Ollama's template emits, and it is bound
            rather than defaulted so a future caller cannot silently lose it.
            """

            def __call__(self, **kwargs: Any):
                kwargs.setdefault("enable_thinking", False)
                return super().__call__(**kwargs)

        # Metadata is read from a vocab-only load: the template is needed to
        # build the handler, and the handler is needed to construct the model,
        # so the weights would otherwise have to be loaded twice.
        probe = Llama(model_path=path, vocab_only=True, verbose=verbose)
        template = probe.metadata.get("tokenizer.chat_template")
        if not template:
            raise ValueError(
                f"{path} exposes no tokenizer.chat_template. Generating without "
                f"one does not fail — it degenerates into fluent repetition that "
                f"reads as a working baseline — so this refuses instead."
            )

        # Kept as well as installed: the head boundary is located in this
        # formatter's own rendering, which must be the rendering the handler
        # evaluates (checked after every call in `_check_evaluated`).
        self._formatter = _NoThinkFormatter(
            template=template,
            eos_token=config.LLAMACPP_EOS_TOKEN,
            bos_token="",
            add_generation_prompt=True,
        )
        handler = self._formatter.to_chat_handler()

        self._llama = Llama(
            model_path=path, n_ctx=context, verbose=verbose, chat_handler=handler
        )
        require_prefix_truncation(self._llama)

        # How many leading cached positions were evaluated with NO vector. Only
        # these may be reused; positions past them carry some call's vector.
        self._clean = 0

        # LL.6's carry snapshot (ruled for production 2026-12-19): see `warm`.
        self._warm_tokens: list[int] | None = None
        self._warm_state = None
        self.last_restore: dict | None = None
        """DIAGNOSTIC: how the last reply's prompt met the snapshot. Read by nothing that decides."""

        # ── The control-vector path ─────────────────────────────────────────
        import llama_cpp.llama_cpp as binding

        self._binding = binding

        # ── The abort path ──────────────────────────────────────────────────
        # llama.cpp consults this callback between graph computations, in prompt
        # evaluation and in every token's decode alike; returning True makes
        # llama_decode return an error, which llama-cpp-python raises. The ctypes
        # function object is held on the instance for the context's lifetime: the C
        # side keeps only its pointer, and a collected callback is a crash.
        import threading

        self._abort_requested = threading.Event()
        self._abort_callback = binding.ggml_abort_callback(
            lambda _data: self._abort_requested.is_set()
        )
        binding.llama_set_abort_callback(self._llama.ctx, self._abort_callback, None)

        self._set_cvec_fn = binding.llama_set_adapter_cvec
        # **Asserted, not re-declared.** The binding already declares both, and
        # re-declaring would mutate a shared object for every other user in the
        # process. An undeclared `restype` defaults to `c_int` and silently
        # truncates the 64-bit data pointer, so a missing declaration has to
        # stop the run rather than be repaired in passing.
        if self._set_cvec_fn.argtypes is None or self._set_cvec_fn.restype is None:
            raise RuntimeError(
                "llama_set_adapter_cvec has no argtypes/restype in this build of "
                "llama-cpp-python. Calling it would silently truncate the 64-bit "
                "data pointer to c_int; refusing rather than steering blind."
            )
        # `llama_apply_adapter_cvec` is NEVER called: it carries no argtypes and
        # is absent from llama.dll entirely.

        self._n_layer = int(binding.llama_model_n_layer(self._llama.model))
        self._n_embd = int(binding.llama_model_n_embd(self._llama.model))
        # Verification (a): the buffer's shape is checked against the model
        # before anything is handed across the ctypes boundary, because a
        # mismatch there is a buffer-size error and not a wrong answer.
        self._vectors = vectors or ControlVectors(
            n_layer=self._n_layer, n_embd=self._n_embd
        )
        self._applied: np.ndarray | None = None

    # ── Steering ────────────────────────────────────────────────────────────

    def _set_cvec(self, buffer: np.ndarray) -> None:
        # Held on the instance for the duration of the call. The data is copied
        # into ggml tensors by the callee, but keeping the reference costs
        # nothing and removes a lifetime question from a ctypes boundary.
        self._applied = np.ascontiguousarray(buffer, dtype=np.float32)
        code = self._set_cvec_fn(
            self._llama.ctx,
            self._applied.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_ulonglong(self._applied.size),
            self._n_embd,
            1,
            self._n_layer,
        )
        if code != 0:
            self._applied = None
            raise RuntimeError(f"llama_set_adapter_cvec refused the buffer: {code}")

    def _clear_cvec(self) -> None:
        """`data = NULL` clears it. The cvec lives on the CONTEXT and persists.

        The return code is checked, and `_applied` is released only once the
        clear is confirmed. A failed clear therefore leaves the backend refusing
        every later call, rather than generating under a vector it believes is
        gone.
        """
        code = self._set_cvec_fn(
            self._llama.ctx, None, ctypes.c_ulonglong(0), self._n_embd, 1,
            self._n_layer,
        )
        if code != 0:
            raise RuntimeError(f"llama_set_adapter_cvec refused to clear: {code}")
        self._applied = None

    # ── The prompt cache ────────────────────────────────────────────────────

    def _keep(self, wanted: Sequence[int]) -> int:
        """Cut the cache back to the longest prefix of `wanted` it may reuse.

        Only positions evaluated with no vector are reusable here, because a
        reused position keeps whatever vector computed it and every caller of
        this wants `wanted` unsteered. The positions past the kept prefix are
        dropped from the bookkeeping now and from the KV cache by the next
        decode, which removes everything from `n_tokens` onward before it
        evaluates.
        """
        kept = min(_common_prefix(self._llama._input_ids, wanted), self._clean)
        if kept == 0:
            self._llama.reset()
        else:
            self._llama.n_tokens = kept
        self._clean = kept
        return kept

    def _head_boundary(
        self, rendered: str, added_special: bool, prompt: str,
        head: int | None, tokens: Sequence[int],
    ) -> int:
        """Where the static head ends, in tokens of the full rendered prompt.

        The head is rendered with the same template prefix, tokenised the same
        way, and the boundary is the run of tokens it shares with the full
        prompt. A token that spans the last head character and the first
        state-dependent one ends that run a token early: shared tokens with
        identical predecessors cover identical text, so the boundary can cost
        a token of reuse but can never place state-dependent text in the
        unsteered part.
        """
        if not head:
            return 0
        start = rendered.find(prompt)
        if start < 0:
            raise RuntimeError(
                "the chat template did not carry the prompt verbatim, so the "
                "head cannot be located in it — refusing rather than guessing "
                "a boundary"
            )
        head_tokens = self._llama.tokenize(
            rendered[: start + head].encode("utf-8"),
            add_bos=not added_special,
            special=True,
        )
        boundary = _common_prefix(tokens, head_tokens)
        if boundary >= len(tokens):
            # The template closes the turn after the prompt, so the head cannot
            # cover the whole rendering. If it does, the rendering is not what
            # this class believes it is.
            raise RuntimeError(
                f"the head covers all {len(tokens)} prompt tokens — nothing "
                f"would be left for the vector to steer"
            )
        return boundary

    def _check_evaluated(self, tokens: Sequence[int]) -> None:
        """Confirm the model evaluated exactly the tokens the head was cut from.

        The boundary is computed on this class's rendering, and
        `create_chat_completion` renders the prompt again. If the two ever
        differed, the library's prefix match would stop short of the head and
        re-evaluate part of it under the vector — the contract broken with
        nothing failing. So the evaluated prompt is compared against ours and a
        mismatch is refused.
        """
        evaluated = [int(t) for t in self._llama.input_ids[: len(tokens)]]
        if self._llama.n_tokens < len(tokens) or evaluated != list(tokens):
            raise RuntimeError(
                "the prompt the model evaluated is not the prompt the head "
                "boundary was computed on — part of the head may have been "
                "evaluated under the control vector"
            )

    # ── Role turns: the only way her prompts are built (R2, R3) ────────────
    ROLES = ("user", "assistant")
    """The template's own role names. The lead's words go in `user`, hers in `assistant` —
    assigned by KNOWN SOURCE by the caller; nothing here decides whose words are whose."""

    def opener(self) -> str:
        """The template's own opening of her turn, as it follows any conversation.

        The template cannot render an empty conversation — it indexes `messages[0]` and
        raises `list object has no element 0`. What it appends after every conversation
        is her turn's opening with the thinking switch applied, so that string is taken
        from its own rendering of a one-turn conversation rather than written here. The
        placeholder turn used to find it is cut away before anything is tokenised, and
        the assertion below refuses a template that does not close turns the way this
        assumes.
        """
        marker = "⁣opener-probe⁣"
        rendered = self._formatter(messages=[{"role": "user", "content": marker}]).prompt
        tail = rendered[rendered.index(marker) + len(marker):]
        close = config.LLAMACPP_EOS_TOKEN + "\n"
        if not tail.startswith(close) or "<|im_start|>assistant" not in tail:
            raise RuntimeError(f"the template does not close a turn as expected: {tail!r}")
        return tail[len(close):]

    def prompt_fits(self, turns: Sequence[tuple[str, str]]) -> bool:
        """Whether `turns` leave at least one context position to generate into.

        The structural boundary R3's conversation meets (see `nyrel.llm.turns`): the library
        raises once a prompt reaches the context (llama.py:1344-1346), so this is the test a
        caller needs to leave out the oldest turns rather than fail the reply.
        """
        return len(self.turn_tokens(turns)) < self._llama.n_ctx()

    _SLOT_OPEN, _SLOT_CLOSE = "", ""
    """Private-use characters marking where a turn's text goes in the template's skeleton."""

    def turn_tokens(self, turns: Sequence[tuple[str, str]]) -> list[int]:
        """The exact tokens a reply's prompt reaches the model as (E6, 2026-10-19).

        The template's own STRUCTURE — role markers, the think switch's empty block — is
        tokenized with the model's special tokens recognised. Every turn's TEXT — the lead's
        words, her own — is tokenized as PLAIN TEXT, so a marker string inside it ("<|im_start|>"
        typed or transcribed) stays words and can never open or close a turn. Role markers come
        only from known source (R2). The thought stream already works this way (`stream_tokens`).

        Done by rendering the template with a placeholder for each turn's text and tokenizing
        the pieces apart. The pieces must rebuild the prompt `render_turns` gives EXACTLY; if
        the template ever changed a turn's text, separating structure from content would no
        longer be exact, and that is refused rather than mis-tokenized. For text with no marker
        string the tokens are the same as tokenizing the whole prompt at once (model tier test).
        """
        rendered = self.render_turns(turns)
        if not turns:
            return [int(t) for t in self._llama.tokenize(rendered.encode("utf-8"), add_bos=False, special=True)]
        for _, text in turns:
            if self._SLOT_OPEN in text or self._SLOT_CLOSE in text:
                raise ValueError("a turn's text carries the private-use characters the prompt's "
                                 "placeholders use; refused rather than mis-split")
        slots = [f"{self._SLOT_OPEN}{i}{self._SLOT_CLOSE}" for i in range(len(turns))]
        skeleton = self.render_turns([(role, slot) for (role, _), slot in zip(turns, slots)])
        if any(skeleton.count(slot) != 1 for slot in slots):
            raise RuntimeError("the chat template does not place each turn's text exactly once; refused")
        pattern = re.compile(rf"({re.escape(self._SLOT_OPEN)}\d+{re.escape(self._SLOT_CLOSE)})")
        tokens: list[int] = []
        rebuilt: list[str] = []
        for piece in pattern.split(skeleton):
            if pattern.fullmatch(piece):
                text = turns[int(piece[1:-1])][1]
                special = False
            else:
                text = piece
                special = True
            rebuilt.append(text)
            if text:
                tokens.extend(int(t) for t in self._llama.tokenize(
                    text.encode("utf-8"), add_bos=False, special=special))
        if "".join(rebuilt) != rendered:
            raise RuntimeError("the chat template changed a turn's text, so structure and content "
                               "cannot be tokenized apart exactly; refused")
        return tokens

    def render_turns(self, turns: Sequence[tuple[str, str]]) -> str:
        """The prompt for `turns`, exactly as the model will receive it.

        Validated, never coerced: an unknown role or a non-string turn is refused. No
        text is added — no suffix, no label. `/no_think` is not appended (R2); the
        template's own `enable_thinking=False` switch, bound in `__init__`, is the only
        thinking control.
        """
        for role, text in turns:
            if role not in self.ROLES:
                raise ValueError(f"unknown role {role!r}; the template's roles are {self.ROLES}")
            if not isinstance(text, str):
                raise TypeError(f"a turn's text must be a string, got {type(text).__name__}")
        if not turns:
            return self.opener()
        return self._formatter(
            messages=[{"role": role, "content": text} for role, text in turns]
        ).prompt

    @property
    def window(self) -> int:
        """The context window, in tokens: the carry's only limit (L1, D2)."""
        return int(self._llama.n_ctx())

    # ── LL.6: the carry snapshot (ruled for production 2026-12-19) ──────────
    # Moved unchanged from f5's harness (`artifacts/memory_2026_10/f4_warm.py`, register LL.6).
    # The problem it solves: her thinking during idle reuses the one context, so the carried
    # exchanges are gone from its cache when he speaks again, and a full window takes minutes to
    # re-read (round 5: a median 425 s). It cannot change what she sees: the prompt is built
    # exactly as before, `generate_turns` checks the evaluated tokens against it, and the
    # snapshot's positions are the same tokens computed with no vector, as every reused position
    # must be. A wrong prediction reuses the common prefix and evaluates the rest, as now.

    def carry_prefix_tokens(self, turns: Sequence[tuple[str, str]]) -> list[int]:
        """The carried turns' tokens, through the role marker of his next turn: the part of every
        prompt that follows them which does not depend on his words.

        Rendered WITH his next turn present, because Qwen3's template renders her last turn
        differently when it ends the conversation (an empty think block before it) than when his
        turn follows it. His turn's text is left empty and cut away: it is never sent, only
        tokenized to find the boundary. Refused if the rendering does not end as the template's
        turn close plus her reply's opening."""
        if not turns:
            raise RuntimeError("no carried turns; nothing to pre-compute")
        tokens = self.turn_tokens(list(turns) + [("user", "")])
        close = (config.LLAMACPP_EOS_TOKEN + "\n" + self.opener()).encode("utf-8")
        tail = [int(t) for t in self._llama.tokenize(close, add_bos=False, special=True)]
        if tokens[-len(tail):] != tail:
            raise RuntimeError("the rendering does not end with a turn close and her reply's opening; refused")
        return tokens[:-len(tail)]

    def warm(self, turns: Sequence[tuple[str, str]]) -> int:
        """Evaluate the predicted carry with no vector and keep a snapshot. Returns the tokens it
        holds. Abortable like any evaluation: an abort leaves no snapshot."""
        self._preflight()                                   # no vector may be installed
        self.forget_warm()
        prefix = self.carry_prefix_tokens(turns)
        kept = self._keep(prefix)
        if kept < len(prefix):
            try:
                self._llama.eval(prefix[kept:])
            except Exception as error:
                self._reraise_as_abort(error)
                raise
        self._clean = len(prefix)
        self._warm_tokens = list(prefix)
        self._warm_state = self._llama.save_state()
        return len(prefix)

    def forget_warm(self) -> None:
        self._warm_tokens, self._warm_state = None, None

    def _restore(self, turns: Sequence[tuple[str, str]]) -> None:
        """Load the snapshot when it shares more of this prompt than the live cache may reuse,
        keeping the live sampling seed (`load_state` would restore the snapshot's)."""
        self.last_restore = None
        if self._warm_state is None:
            return
        wanted = self.turn_tokens(turns)[:-1]
        live = min(_common_prefix(self._llama._input_ids, wanted), self._clean)
        stored = _common_prefix(self._warm_tokens, wanted)
        if stored > live:
            seed = self._llama._seed
            self._llama.load_state(self._warm_state)
            self._llama._seed = seed                        # the live sampling chain, not the snapshot's
            self._clean = len(self._warm_tokens)
        self.last_restore = {"live_reusable": live, "snapshot_shares": stored, "loaded": stored > live}

    def generate_turns(
        self,
        turns: Sequence[tuple[str, str]],
        temperature: float,
        coordinate: object | None = None,
    ) -> str:
        """Her next words after `turns`, steered by `coordinate`.

        **The whole prompt is evaluated with no vector; the vector steers her new words.**
        Everything before the final prompt token is coordinate-independent, so a growing
        conversation is reused from the cache turn after turn instead of re-read at every
        reply — measured prompt evaluation is 10-28 tok/s, so re-reading a 1,000-token
        history would cost 36-100 s per reply. The final prompt token is left for the
        library to evaluate, as it always must be (see `_keep`), and it is evaluated under
        the vector along with everything generated. A design choice disclosed in the
        revision assessment, not dictated by R7.

        The prompt is passed to the model as the exact tokens rendered here, and the
        model's evaluation is checked against them, so what was measured is what ran.
        """
        self._preflight()
        self._restore(turns)
        buffer = self._vectors.buffer(coordinate) if coordinate is not None else None
        tokens = self.turn_tokens(turns)
        boundary = len(tokens) - 1
        kept = self._keep(tokens[:boundary])
        if kept < boundary:
            # No vector is installed here: `_preflight` checked `_applied`.
            try:
                self._llama.eval(tokens[kept:boundary])
            except Exception as error:
                self._reraise_as_abort(error)
                raise
        self._clean = boundary
        if buffer is not None:
            self._set_cvec(buffer)

        from nyrel.llm.confidence import ConfidenceTap

        tap = ConfidenceTap()
        self.last_trace = None
        sampling = {} if self._sampling_seed is None else {"seed": self._sampling_seed}
        edge = WindowEdge(len(tokens), config.LLAMACPP_MAX_TOKENS, self._llama.n_ctx())
        try:
            completion = self._llama.create_completion(
                prompt=list(tokens),
                temperature=temperature,
                top_k=config.LLAMACPP_TOP_K,
                top_p=config.LLAMACPP_TOP_P,
                repeat_penalty=config.LLAMACPP_REPEAT_PENALTY,
                stop=list(config.LLAMACPP_STOP),
                max_tokens=config.LLAMACPP_MAX_TOKENS,
                logits_processor=[tap],
                stopping_criteria=edge,     # the library only calls it, as it calls a list of them
                **sampling,
            )
        except Exception as error:
            self._reraise_as_abort(error)
            raise
        finally:
            if buffer is not None:
                self._clear_cvec()
        self._check_evaluated(tokens)
        if buffer is None:
            self._clean = self._llama.n_tokens
        reply = completion["choices"][0]["text"] or ""
        generated = [int(t) for t in self._llama.input_ids[len(tokens):self._llama.n_tokens]]
        if (completion["choices"][0].get("finish_reason") == "stop" and not edge.fired
                and len(generated) == completion["usage"]["completion_tokens"]):
            self.last_trace = tap.trace(reply, generated, lambda t: self._llama.detokenize([t]))
        if self.last_trace is None:
            self.untraced += 1
        return reply

    # ── Her stream: thinking as one continuous text (B1; lead's ruling 2026-10-13) ──
    STREAM_ENDS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")
    """The model's own markers that end a line of thought when it emits one as a TOKEN: its two
    end tokens, and the opening of a turn (a role marker has no place in a stream). They are
    compared as token ids, never placed in a prompt and never matched as text — matched as
    text they do nothing, because a special token renders as nothing in what she writes."""

    _stream_end_ids: frozenset | None = None

    def _stream_ends(self) -> frozenset:
        if self._stream_end_ids is None:
            ids = []
            for marker in self.STREAM_ENDS:
                tokens = self._llama.tokenize(marker.encode("utf-8"), add_bos=False, special=True)
                if len(tokens) != 1:
                    raise RuntimeError(f"{marker!r} is {len(tokens)} tokens in this model, not one; "
                                       f"a stream's end cannot be recognised — refused")
                ids.append(int(tokens[0]))
            self._stream_end_ids = frozenset(ids)
        return self._stream_end_ids

    THINK_CLOSE = "</think>"
    """The model's own close of a thinking block. In a stream (delegated ruling, 2026-10-14):
    before any word it is passed over, like leading newlines; after her words it ends the
    thought. Never kept in her text. Compared as a token id, like `STREAM_ENDS`."""

    _think_close_ids: frozenset | None = None

    def _think_close(self) -> frozenset:
        if self._think_close_ids is None:
            tokens = self._llama.tokenize(self.THINK_CLOSE.encode("utf-8"), add_bos=False, special=True)
            if len(tokens) != 1:
                raise RuntimeError(f"{self.THINK_CLOSE!r} is {len(tokens)} tokens in this model, not one; "
                                   f"it cannot be recognised in a stream — refused")
            self._think_close_ids = frozenset({int(tokens[0])})
        return self._think_close_ids

    def stream_tokens(self, lines: Sequence[str]) -> list[int]:
        """The exact tokens a stream of her own lines reaches the model as.

        Each line followed by one newline, in the order given, and nothing else: no template,
        no role marker, no text of ours. The newline is the one thing placed (it is what
        separates her lines, and what she ends a line with — the ruling's "newline stop").
        Her words are tokenised as plain text, so a marker she happened to write stays words.

        With no lines at all there is nothing to render, and a model cannot continue from
        zero tokens: the prompt is then the model's own beginning-of-text token, read from the
        model file, not written here. With any line present, no such token is placed.
        """
        for line in lines:
            if not isinstance(line, str):
                raise TypeError(f"a line of her stream must be a string, got {type(line).__name__}")
        text = "".join(line + "\n" for line in lines)
        tokens = [int(t) for t in self._llama.tokenize(text.encode("utf-8"), add_bos=False, special=False)]
        return tokens or [int(self._llama.token_bos())]

    def render_stream(self, lines: Sequence[str]) -> str:
        """`stream_tokens` as text, special tokens shown — for audits of what reached her."""
        return self._llama.detokenize(self.stream_tokens(lines), special=True).decode("utf-8", "replace")

    def stream_fits(self, lines: Sequence[str]) -> bool:
        """Whether a stream leaves at least one context position to write into (D2)."""
        return len(self.stream_tokens(lines)) < self._llama.n_ctx()

    def generate_stream(
        self,
        lines: Sequence[str],
        temperature: float,
        coordinate: object | None = None,
    ) -> str:
        """Her next line of thought after her own earlier lines, steered by `coordinate`.

        As `generate_turns`: the stream so far is evaluated with no vector and is reused from
        the cache; the vector steers her new words only. What differs is the end. There is no
        end-of-turn in a stream, so she writes until the first newline that follows something
        she has written (newlines before any word are passed over, not taken as an empty
        line), or until the model emits one of its own end markers (`STREAM_ENDS`), or the
        context is full. The line is returned without the newline; a line with no words comes
        back empty and the reasoner refuses it, as it refuses an empty reply.

        Generated token by token rather than through the library's completion call, because
        that call cannot tell an end token from a stop string, and renders a special token as
        nothing — a turn opening in the middle of a stream would pass unseen. No confidence
        trace is taken: a thought is never voiced (R9), and the trace has no other consumer.
        """
        self._preflight()
        buffer = self._vectors.buffer(coordinate) if coordinate is not None else None
        tokens = self.stream_tokens(lines)
        ends = self._stream_ends()
        think_close = self._think_close()
        boundary = len(tokens) - 1
        kept = self._keep(tokens[:boundary])
        if kept < boundary:
            try:
                self._llama.eval(tokens[kept:boundary])
            except Exception as error:
                self._reraise_as_abort(error)
                raise
        self._clean = boundary
        room = self._llama.n_ctx() - len(tokens) - 1
        limit = room if config.LLAMACPP_MAX_TOKENS is None else min(room, config.LLAMACPP_MAX_TOKENS)
        if buffer is not None:
            self._set_cvec(buffer)
        self.last_trace = None
        seed = self._sampling_seed
        if seed is None:
            # The library's own chain, exactly as its completion call advances it (see `reseed`).
            import random

            seed = random.Random(self._llama._seed).randint(0, 2 ** 32)
        out: list[int] = []
        produced = 0
        text = ""
        try:
            self._llama.set_seed(seed)
            for token in self._llama.generate(
                    list(tokens), top_k=config.LLAMACPP_TOP_K, top_p=config.LLAMACPP_TOP_P,
                    temp=temperature, repeat_penalty=config.LLAMACPP_REPEAT_PENALTY, reset=True):
                token = int(token)
                produced += 1      # every token takes a context position, kept or passed over
                if token in ends:
                    break
                if token in think_close:
                    if text.strip():
                        break      # after her words: ends the thought (ruling 2026-10-14)
                    if produced >= limit:
                        break
                    continue       # before any word: passed over, like leading newlines
                out.append(token)
                text = self._llama.detokenize(out, prev_tokens=tokens).decode("utf-8", "replace")
                if "\n" in text.lstrip() or produced >= limit:
                    break
        except Exception as error:
            self._reraise_as_abort(error)
            raise
        finally:
            if buffer is not None:
                self._clear_cvec()
        self._check_evaluated(tokens)
        if buffer is None:
            self._clean = self._llama.n_tokens
        return text.lstrip().split("\n")[0].rstrip()

    def _preflight(self) -> None:
        """Refuse to start under a leftover vector or a pending abort."""
        if self._applied is not None:
            raise RuntimeError(
                "a control vector from an earlier call is still installed — "
                "refusing to generate under it"
            )
        if self._abort_requested.is_set():
            from nyrel.llm.backend import GenerationAborted

            raise GenerationAborted("abort was requested before this generation started")

    def generate(
        self,
        prompt: str,
        temperature: float,
        coordinate: object | None = None,
        head: int | None = None,
    ) -> str:
        """Return the model's reply as text, under Ollama's conditions.

        NOT her path after the revision: her prompts go through `generate_turns` (R2, R3).
        This remains for the measurement tools and the historical tests that used it.

        The prompt arrives exactly as the reasoner built it. `/no_think` is
        appended to the message CONTENT rather than to the prompt, reproducing
        what Ollama's template does to the last user turn; the reasoner's own
        prompt text is unchanged.

        **`coordinate` steers this one generation and nothing after it.** The
        vector is installed before the call and cleared in a `finally`, so a
        generation that raises cannot leave a vector on the context for the next
        one to inherit — and the next call may well be a different Micro-AI
        reading a different coordinate.

        **`head` is evaluated before the vector is installed.** A steered call
        reuses whatever clean prefix of the head is cached, evaluates the rest
        of the head with no vector, then installs the vector for everything
        after it. Without a head a steered call reuses nothing, because every
        position it evaluates must carry its vector. An unsteered call reuses
        any clean prefix.
        """
        check_head(prompt, head)
        if self._applied is not None:
            raise RuntimeError(
                "a control vector from an earlier call is still installed — "
                "refusing to generate under it"
            )
        if self._abort_requested.is_set():
            # An abort that arrived between two generations of one job: the job was
            # interrupted, so its next generation must not run.
            from nyrel.llm.backend import GenerationAborted

            raise GenerationAborted("abort was requested before this generation started")
        buffer = self._vectors.buffer(coordinate) if coordinate is not None else None

        messages = [{"role": "user", "content": prompt + config.LLAMACPP_NO_THINK}]
        rendered = self._formatter(messages=messages)
        tokens = self._llama.tokenize(
            rendered.prompt.encode("utf-8"),
            add_bos=not rendered.added_special,
            special=True,
        )

        if buffer is None:
            # Unsteered throughout, so every clean cached position is reusable.
            # One token is always left to evaluate, as the library itself does:
            # a cache cut to exactly the prompt would reach its exact-hit
            # branch, which samples from whatever logits were decoded last.
            self._keep(tokens[:-1])
        else:
            boundary = self._head_boundary(
                rendered.prompt, rendered.added_special, prompt, head, tokens
            )
            kept = self._keep(tokens[:boundary])
            if kept < boundary:
                # No vector is installed here: `_applied` was checked above.
                try:
                    self._llama.eval(tokens[kept:boundary])
                except Exception as error:
                    self._reraise_as_abort(error)
                    raise
            self._clean = boundary
            self._set_cvec(buffer)
        # The model's own confidence is read while it generates, by a logits_processor
        # that returns the logits unchanged (nyrel.llm.confidence). Reset first, so a
        # call that raises leaves no earlier call's trace looking current.
        # A plain list, not llama_cpp.LogitsProcessorList: the sampler only iterates it
        # (llama.py, _init_sampler), and importing the class here pulled the native
        # library into stub-tier tests that drive this method with a fake model.
        from nyrel.llm.confidence import ConfidenceTap

        tap = ConfidenceTap()
        self.last_trace = None
        sampling = {} if self._sampling_seed is None else {"seed": self._sampling_seed}
        try:
            completion = self._llama.create_chat_completion(
                messages=messages,
                temperature=temperature,
                top_k=config.LLAMACPP_TOP_K,
                top_p=config.LLAMACPP_TOP_P,
                repeat_penalty=config.LLAMACPP_REPEAT_PENALTY,
                stop=list(config.LLAMACPP_STOP),
                max_tokens=config.LLAMACPP_MAX_TOKENS,
                logits_processor=[tap],
                **sampling,
            )
        except Exception as error:
            # The `finally` below still clears the vector: an aborted generation leaves
            # nothing installed, exactly as a failed one does.
            self._reraise_as_abort(error)
            raise
        finally:
            if buffer is not None:
                self._clear_cvec()
        self._check_evaluated(tokens)
        if buffer is None:
            # Everything this call evaluated, prompt and reply, was unsteered.
            self._clean = self._llama.n_tokens
        reply = completion["choices"][0]["message"]["content"] or ""
        # Every generated token is in the context only when generation ended on its own
        # end-of-turn; a generation cut off by the context limit ends on a token that
        # was never evaluated, so its trace is not attempted.
        generated = [int(t) for t in self._llama.input_ids[len(tokens):self._llama.n_tokens]]
        if (completion["choices"][0].get("finish_reason") == "stop"
                and len(generated) == completion["usage"]["completion_tokens"]):
            self.last_trace = tap.trace(reply, generated, lambda t: self._llama.detokenize([t]))
        if self.last_trace is None:
            self.untraced += 1
        return reply
