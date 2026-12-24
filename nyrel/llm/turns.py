"""Her reasoner after the revision: role turns in for a reply, her own stream in for a thought,
text out (R1, R2, R3, R7; B1 as ruled for production on 2026-10-13).

**A reply** is given the conversation as turns: the lead's words in the other-person turn and
hers in her own (known source, never a label). No instruction, no heading, no number, no JSON
request. The template's role markers and its own `enable_thinking=False` switch are the only
structure; `/no_think` is not appended (1.2 measured thinking stays off without it: 0 of 10
think tags, mean 65 tokens against 57 with the suffix).

**A thought** is given no turns at all: her own earlier lines as one continuous text, each
closed by a newline, and she writes the next line (`think`). Conversation keeps its role turns
(the lead dropped conversation-as-a-stream on 2026-10-13: without a marker she spoke as the lead).

**Validated, never coerced.** A reply with no text is refused, as before. A reply carrying think
markup is refused too: thinking that leaked would otherwise be spoken and stored.

**The context boundary (R3, ruled by D2).** A prompt is either in the context or not — there is
no half-included turn — so when the conversation outgrows the context window the oldest turns
are left out, newest kept. The only boundary is the window itself (`LLAMACPP_N_CTX`), a property
of the model and the machine rather than a chosen count; what leaves immediate memory remains
in long-term memory. R3 asked for "never a cut-off", which cannot hold inside a finite prompt;
D2 (2026-09-30) rules that the window is immediate memory's only limit.
"""

from __future__ import annotations

import math
from typing import Sequence

from nyrel import config
from nyrel.emotion.pad import PADCoordinate
from nyrel.llm.emission import EmissionError
from nyrel.runtime.reasoner import Reasoned, Turn

ROLE = {True: "assistant", False: "user"}
"""Known source to the template's roles: her words in her own turn, the lead's in the other's."""


class TurnReasoner:
    def __init__(self, backend) -> None:
        if not getattr(backend, "steers", False):
            raise ValueError(f"{type(backend).__name__} cannot steer; under R7 emotion reaches "
                             f"her by control vector only")
        self._backend = backend
        self._refusals: dict[str, int] = {}
        self.left_out = 0
        """Turns left out because the prompt would not fit the context — counted, so the
        structural boundary is visible whenever it acts."""

    @property
    def refusals_by_kind(self) -> dict[str, int]:
        return dict(self._refusals)

    def carry_window(self):
        """The carry's window test (L1, ruled for production 2026-12-19), in the backend's own
        tokens: `fits(turns, room)` says whether the whole reply prompt plus `room` more tokens
        still leaves her reply `config.CARRY_REPLY_ROOM` positions inside the context window;
        `count(text)` is the token count of one turn of the lead's holding `text` (LL.6's room
        for his next words, a number, never text). None when the backend cannot measure a
        prompt (no `turn_tokens` or no `window`): the orchestrator then carries nothing."""
        tokens = getattr(self._backend, "turn_tokens", None)
        window = getattr(self._backend, "window", None)
        if tokens is None or window is None:
            return None

        def fits(turns: Sequence[Turn], room: int) -> bool:
            rendered = [(ROLE[turn.hers], turn.text) for turn in turns]
            return len(tokens(rendered)) + room + config.CARRY_REPLY_ROOM <= window

        def count(text: str) -> int:
            return len(tokens([(ROLE[False], text)]))

        return fits, count

    def prepare_carry(self, turns: Sequence[Turn]) -> int | None:
        """LL.6: hand the predicted carry to the backend to pre-compute and keep (no vector).
        Returns the tokens it holds, or None when the backend keeps no snapshot."""
        warm = getattr(self._backend, "warm", None)
        if warm is None or not turns:
            return None
        return warm([(ROLE[turn.hers], turn.text) for turn in turns])

    def reply(self, conversation: Sequence[Turn], coordinate: PADCoordinate) -> Reasoned:
        return self._next(conversation, coordinate)

    def think(self, memory: Sequence[Turn], coordinate: PADCoordinate) -> Reasoned:
        """Her next line of thought: ONE CONTINUOUS STREAM of her own text (B1; approved for
        production by the lead, 2026-10-13).

        `memory` is her own earlier lines in the order she wrote them. They reach the model as
        plain text, each followed by one newline — no role marker, no turn, no template — and
        she writes one more line. With nothing before it, a thought begins from the model's
        own beginning-of-text token (the backend's `stream_tokens`), which is what "render
        nothing" comes to for a model that cannot start from zero tokens.

        **Only her own words.** The lead's words are not part of her stream: with no role
        marker there is nothing to say whose they are, and measured (pilot, 2026-10-10) she
        then carries on AS the lead. A turn that is not hers is refused here, not dropped
        quietly — which lines she is given is the caller's decision, made by known source.

        When the stream outgrows the context window its OLDEST lines leave (D2), counted in
        `left_out` as for a conversation. A thought with no words, with think markup, or
        running over more than one line is refused and counted by cause.
        """
        if any(not turn.hers for turn in memory):
            raise ValueError("a thought continues her own text; the lead's words are not part "
                             "of her stream and were refused rather than passed in unmarked")
        generate = getattr(self._backend, "generate_stream", None)
        if generate is None:
            raise ValueError(f"{type(self._backend).__name__} cannot continue a stream of text; "
                             f"thinking is a stream since 2026-10-13")
        lines = [turn.text for turn in memory]
        fits = getattr(self._backend, "stream_fits", None)
        while fits is not None and lines and not fits(lines):
            lines = lines[1:]
            self.left_out += 1
        thought = generate(lines, config.LLM_TEMPERATURE_CONVERSATION, coordinate=coordinate)
        self._validate(thought)
        if "\n" in thought.strip():
            self._refused("more_than_one_line")
            raise EmissionError("the thought runs over more than one line; refused rather than stored")
        return Reasoned(text=thought)

    def react(self, text: str) -> PADCoordinate | None:
        """Q1: her reaction to `text`, read behind the backend seam with no vector applied.

        None when the backend cannot read (`reads` false or absent) or the reading is refused.
        A reading is model-derived input and is VALIDATED here, never repaired: three finite
        numbers, or it is refused and counted (`reading_refused`) and the caller falls back to
        reflexes and randomness. It is not clamped: a reading past a pole is a sentence more
        extreme than the pole examples, and bounding happens once, in `decide`."""
        if not getattr(self._backend, "reads", False):
            return None
        reading = self._backend.read_reaction(text)
        try:
            values = tuple(float(value) for value in reading)
        except (TypeError, ValueError):
            values = ()
        if len(values) != 3 or not all(math.isfinite(value) for value in values):
            self._refused("reading_refused")
            return None
        return PADCoordinate(*values)

    # ── the one operation ─────────────────────────────────────────────────
    def _next(self, turns: Sequence[Turn], coordinate: PADCoordinate) -> Reasoned:
        rendered = [(ROLE[turn.hers], turn.text) for turn in turns]
        fits = getattr(self._backend, "prompt_fits", None)
        while fits is not None and len(rendered) > 1 and not fits(rendered):
            rendered = rendered[1:]
            self.left_out += 1
        reply = self._backend.generate_turns(
            rendered, config.LLM_TEMPERATURE_CONVERSATION, coordinate=coordinate)
        self._validate(reply)
        trace = getattr(self._backend, "last_trace", None)
        if trace is not None and getattr(trace, "reply", None) != reply:
            trace = None
        return Reasoned(text=reply, trace=trace)

    def _validate(self, reply: str) -> None:
        if not reply.strip():
            self._refused("empty_text")
            raise EmissionError("the model produced no text; refused rather than stored or spoken")
        if "<think>" in reply or "</think>" in reply:
            self._refused("thinking_leaked")
            raise EmissionError("the reply carries think markup; refused rather than stored or spoken")

    def _refused(self, kind: str) -> None:
        self._refusals[kind] = self._refusals.get(kind, 0) + 1
