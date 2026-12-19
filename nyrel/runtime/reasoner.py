"""The reasoning seam (§4, §12), after the revision (R1, R2, R3, R7).

**Two voices, one model.** Micro-AI #2 replies to the lead; Micro-AI #3 thinks (R1 removed the
summariser, Micro-AI #1). Both are the same operation — her next words after a sequence of
turns — and differ only in which turns they are given: #2 the recent conversation, #3 her own
memory. Nothing else reaches the model as text (R2): no instruction, no heading, no label, no
number, no request for structured output.

**Turns carry known source, never a label.** A `Turn` says whether the words are hers. The
reasoner puts hers in her own turn and the lead's in the other-person turn — the chat template's
own roles, which R2 allows as structure. No text says whose words are whose.

**No emotion comes back.** R7: emotion reaches her through control vectors only, and no emotion
JSON is asked for or accepted. What the model produces is text. Where her emotional state moves,
EAL decides it from what was said or thought — measured, not reported.

**The stub exists so the whole machine is testable before anything nondeterministic is wired
in**, as before. It now settles through CONTENT: without an emitted emotion to converge, a
thought converges by becoming less novel.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol, Sequence

from nyrel.emotion.pad import PADCoordinate


@dataclass(frozen=True, slots=True)
class Turn:
    """One stretch of words, and whose they are."""

    text: str
    hers: bool
    """Known source: True for her own words (her turn), False for the lead's (the other-person
    turn). Set from the item's origin by the caller; never inferred from the text."""


@dataclass(frozen=True, slots=True)
class Reasoned:
    """What she said or thought. Text only — no coordinate (R7)."""

    text: str
    trace: object | None = None
    """The model's per-token confidence while it generated this text -- a
    `nyrel.llm.confidence.GenerationTrace` -- or None where the backend records none.
    Carried so the voice layer can vary delivery within the utterance. Typed loosely
    because this module must import nothing from the LLM layer, which imports it."""


class Reasoner(Protocol):
    def reply(self, conversation: Sequence[Turn], coordinate: PADCoordinate) -> Reasoned:
        """Micro-AI #2: her next words in the conversation, steered by `coordinate`."""
        ...

    def think(self, memory: Sequence[Turn], coordinate: PADCoordinate) -> Reasoned:
        """Micro-AI #3: her next line of thought, steered by `coordinate`.

        `memory` is HER OWN earlier lines only (thoughts and replies), in the order she wrote
        them: one continuous stream (B1, ruled for production 2026-10-13). The lead's words
        are never in it. It may be empty — genesis begins from nothing. The thought is one
        line."""
        ...

    def react(self, text: str) -> PADCoordinate | None:
        """Her reaction to `text`, READ from her own activations with NO vector applied (Q1).

        A reading, not a coordinate of her state: the midpoint between an axis's two poles
        reads 0 and the poles read -1 and +1, and a sentence more extreme than the poles
        reads past them. It enters `decide` before the single `saturate`, like every other
        term. None means no reading is available — the caller falls back to reflexes and
        randomness and COUNTS it, so a reader that has stopped working is visible."""
        ...


def _folded(value: float) -> float:
    """Reflect a stepping value back into [-1, 1] instead of marching out of it (§18.40)."""
    period = (value + 1.0) % 4.0
    return period - 1.0 if period <= 2.0 else 3.0 - period


class StubReasoner:
    """Deterministic stand-in. No model, no randomness, no hidden state beyond its step.

    Text is derived from the input so distinct situations produce distinct content for the
    content encoder — otherwise every write would collide in ESVC space.

    **Settling, in what it says and in how it reacts to it.** Before the revision the stub
    settled by emitting a coordinate that stepped toward a fixed point; R7 removed emitted
    coordinates. The same double now delivers the same behaviour through the two channels
    that remain:

    * its words — each thought is a fixed core of repeated words plus a share of never-seen
      words, the share shrinking by `settling` each pass;
    * its reaction to its own thought (Q1's reading seam, `react`) — a point that steps by a
      shrinking amount from one thought to the next, exactly as the emitted coordinate did.

    `settling=1.0` keeps every thought wholly new AND every step full-sized: the reasoner
    that never settles, which the convergence tests need in order to show that convergence is
    measured and can fail. The word count is rounded, which is a discretisation — in the test
    double, not in the system.
    """

    LENGTH = 20
    """Words per thought. Fixed, so novelty is a share of the thought, not a length."""

    def __init__(self, settling: float = 0.6, reads: bool = True) -> None:
        """`reads=False` gives a reasoner with no reading at all (`react` returns None),
        which is the case Q1 asks to be handled and reported rather than assumed away."""
        if not 0.0 < settling <= 1.0:
            raise ValueError(f"settling must be in (0, 1], got {settling}")
        self._settling = settling
        self._novelty = 1.0
        self._reads = reads
        self._step = 0.25
        self._reading = PADCoordinate(0.0, 0.0, 0.0)
        self._own: dict[str, PADCoordinate] = {}
        self.calls: list[str] = []

    def react(self, text: str) -> PADCoordinate | None:
        """A stand-in reading. The values mean nothing — they are not emotions, and no test
        may read them as such.

        For one of its own thoughts: the reaction that thought was given when it was thought
        (see `think`) — the stepping point described on the class. For anything else — the
        lead's sentence — a point derived from the words alone: each word hashes to a fixed
        point in [-1, 1]^3 and the reading is their mean, so the same text always reads the
        same, texts sharing words read alike, and new words read somewhere new."""
        self.calls.append("react")
        words = text.split()
        if not self._reads or not words:
            return None
        if text in self._own:
            return self._own[text]
        total = [0.0, 0.0, 0.0]
        for word in words:
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            for axis in range(3):
                total[axis] += int.from_bytes(digest[4 * axis:4 * axis + 4], "big") / 2 ** 31 - 1.0
        return PADCoordinate(*(value / len(words) for value in total))

    def reply(self, conversation: Sequence[Turn], coordinate: PADCoordinate) -> Reasoned:
        self.calls.append("reply")
        # `pass{n}` keeps successive replies distinct content (§18.40, §18.57). The count is
        # of things SAID (replies and thoughts), so reading a reaction does not shift it.
        said = next((turn.text for turn in reversed(conversation) if not turn.hers), "")
        return Reasoned(text=f"response pass{self._said()} to {said}".strip())

    def _said(self) -> int:
        return sum(call != "react" for call in self.calls)

    def think(self, memory: Sequence[Turn], coordinate: PADCoordinate) -> Reasoned:
        self.calls.append("think")
        novel = max(0, min(self.LENGTH, round(self.LENGTH * self._novelty)))
        self._novelty *= self._settling
        words = ["core"] * (self.LENGTH - novel) + [f"pass{self._said()}w{j}" for j in range(novel)]
        text = " ".join(words)
        # The reaction this thought carries: stepped from the last one by a shrinking amount,
        # folded back into range rather than marched out of it (§18.40). Before R7 this was
        # the coordinate the stub emitted; it now reaches the system only if `react` is asked.
        self._reading = PADCoordinate(
            _folded(self._reading.pleasure + self._step),
            self._reading.arousal, self._reading.dominance)
        self._step *= self._settling
        self._own[text] = self._reading
        return Reasoned(text=text)
