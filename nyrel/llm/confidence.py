"""The model's own per-token confidence, read while it generates (§14 voice, item 1).

The voice layer varies pace and hesitation within an utterance from how sure the model
was while producing it. That signal is earned -- the model's next-token distribution --
and this module is where it is read.

**Read through a logits_processor, not through `logprobs=True`.** The documented route
in llama-cpp-python 0.3.35 requires `logits_all=True`: an n_ctx x n_vocab score buffer
(+2.5 GB, 7.9 vs 5.4 GB private) and a full-vocabulary sort in Python per token. A
logits_processor is installed as the FIRST stage of the sampler chain and receives all
151,936 raw logits with neither. Measured (artifacts/voice_v6): its chosen-token
log-probabilities agree with the documented route to 0.0 on all 53 positions; generation
with it is byte-identical to generation without it, at T=0 and seeded T=0.7; its cost is
below run-to-run noise.

**A reader, never a writer.** `ConfidenceTap.__call__` returns the logits it was given,
unchanged. Both quantities are computed at temperature 1 from the raw logits -- the
model's belief, not the sampler's sharpened version of it:

  entropy_nats    H of the full next-token distribution at each generated position.
  logprob_chosen  log p of the token actually sampled there. Not known until the NEXT
                  call reveals which token was chosen, so it is looked up one call late
                  from the previous position's logits, which are kept for exactly that.

**A trace that does not match its reply is not returned.** Token pieces must concatenate
to the reply exactly, one confidence per token, or the voice layer would place one
word's confidence on another. A mismatch yields None -- delivery then has no
within-utterance variation, which is a legitimate state -- rather than a repaired trace.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class GenerationTrace:
    """One generation: the reply, its token pieces, and the model's confidence per token."""

    reply: str
    tokens: tuple[str, ...]
    logprob_chosen: tuple[float, ...]
    entropy_nats: tuple[float, ...]

    def as_delivery_input(self, spoken_text: str) -> dict:
        """The shape `nyrel.voice.delivery.words_from_trace` reads."""
        return {"reply": self.reply, "spoken_text": spoken_text, "tokens": list(self.tokens),
                "logprob_chosen": list(self.logprob_chosen), "entropy_nats": list(self.entropy_nats)}


class ConfidenceTap:
    """A llama-cpp-python logits_processor that records confidence and changes nothing."""

    def __init__(self) -> None:
        self.entropy_nats: list[float] = []
        self.logprob_chosen: list[float] = []
        self._previous: np.ndarray | None = None
        self._previous_log_z: float | None = None

    def __call__(self, input_ids, logits):
        if self._previous is not None:
            self.logprob_chosen.append(float(self._previous[int(input_ids[-1])]) - self._previous_log_z)
        x = np.asarray(logits, dtype=np.float64)          # a copy: the caller's array is untouched
        peak = float(x.max())
        weights = np.exp(x - peak)
        total = float(weights.sum())
        log_z = peak + math.log(total)
        self.entropy_nats.append(log_z - float(np.dot(weights / total, x)))
        self._previous, self._previous_log_z = x, log_z
        return logits

    def trace(self, reply: str, token_ids: Sequence[int],
              detokenize: Callable[[int], bytes]) -> GenerationTrace | None:
        """Pair the recorded confidences with the generated tokens, or None if they do not fit."""
        n = len(token_ids)
        if n == 0:
            return None
        chosen = list(self.logprob_chosen[:n])
        if len(chosen) == n - 1 and self._previous is not None:
            # The generation ended without another sampling call after its last token.
            chosen.append(float(self._previous[int(token_ids[-1])]) - self._previous_log_z)
        if len(chosen) != n or len(self.entropy_nats) < n:
            return None
        # Pieces by incremental decoding, so a character split across two tokens is
        # assigned to the token that completes it and the pieces concatenate exactly.
        raw, pieces, decoded = b"", [], ""
        for t in token_ids:
            raw += detokenize(int(t))
            upto = raw.decode("utf-8", errors="ignore")
            pieces.append(upto[len(decoded):])
            decoded = upto
        if "".join(pieces) != reply:
            return None
        return GenerationTrace(reply=reply, tokens=tuple(pieces), logprob_chosen=tuple(chosen),
                               entropy_nats=tuple(self.entropy_nats[:n]))
