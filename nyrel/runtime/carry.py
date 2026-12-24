"""The carry: her earlier exchanges with the lead, in front of her in every conversation (L1).

**Ruled for production by the lead on 2026-12-19** ("Fix B + the LL.6 snapshot go to
PRODUCTION"), after f5 passed (9 of 10 lives credited him; f4, without B, 5 of 10). This module is
f5's tested rule, moved here unchanged. Its rows in `records/INFLUENCE_REGISTER.md`: F.1 (the score
and the order), LL.3 (chosen again when full), FB.1 (rule B), LL.6 (the snapshot, in the backend).

**What she is given.** Before the current conversation: past exchanges (his turn, then her reply
after it), verbatim, in their original roles, in the order they happened. No label, no separator,
no time text, nothing added. Her thoughts are never part of one (R9).

**Which ones (rule B).** Start from every exchange whole. While the prompt does not fit, drop HER
WHOLE REPLY from the lowest-ranked exchange still holding one; when none is left, drop HIS turn from
the lowest-ranked exchange still holding one. Never trimmed. A dropped reply leaves his turn on its
own, so two of his turns can sit side by side: separate turns, never merged (the lead, 2026-12-06).

**The rank** (F.1, mine, as f5 ran it): the MEAN over the exchange's items with evidence of weight x
self-reference; ties go to the earlier exchange, so the later one loses first; an exchange with no
evidence has no score and ranks last, in time order.

**"Fits"** is the caller's: the whole reply prompt in the backend's own tokens, plus the room left
for her reply (`config.CARRY_REPLY_ROOM`), within the context window. The window is the only limit:
no count and no threshold.

Everything here is classical (no model call). Nothing is keyed to a cluster; exchanges are keyed by
memory item sequence, which is stable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from nyrel.runtime.reasoner import Turn
from nyrel.substrate.items import MemoryItem, Origin


@dataclass(frozen=True, slots=True)
class Exchange:
    """His turn and her reply after it (L3). `reply` is None when nothing of hers followed it."""

    lead: MemoryItem
    reply: MemoryItem | None

    @property
    def items(self) -> tuple[MemoryItem, ...]:
        return (self.lead,) if self.reply is None else (self.lead, self.reply)


@dataclass(frozen=True, slots=True)
class Kept:
    """One exchange under B: his turn kept or not, her reply kept or not (whole, never trimmed)."""

    exchange: Exchange
    his: bool
    hers: bool


def exchanges(items: Sequence[MemoryItem], before: int) -> list[Exchange]:
    """Every exchange wholly among `items[:before]`, in the order it happened, by known source and
    adjacency. Her thoughts are never part of one (R9)."""
    earlier = list(items[:before])
    out = []
    for index, item in enumerate(earlier):
        if item.origin is Origin.LEAD:
            after = earlier[index + 1] if index + 1 < len(earlier) else None
            reply = after if after is not None and after.origin is Origin.EAL_CONVERSATIONAL else None
            out.append(Exchange(item, reply))
    return out


def score(exchange: Exchange) -> float | None:
    """(F.1, mine) The mean of weight x self-reference over the exchange's items with evidence;
    None when none has any (absent, never 0.0)."""
    values = [item.self_referentiality * item.self_reference
              for item in exchange.items if item.self_reference is not None]
    if not values:
        return None
    return sum(values) / len(values)


def order(candidates: Sequence[Exchange]) -> list[Exchange]:
    """(F.1, mine) Descending score; equal scores go to the earlier exchange; unscored last, in
    time order."""
    scored = [(score(e), e.lead.sequence, e) for e in candidates]
    with_score = sorted((s for s in scored if s[0] is not None), key=lambda s: (-s[0], s[1]))
    without = sorted((s for s in scored if s[0] is None), key=lambda s: s[1])
    return [e for _, _, e in with_score + without]


def turns_of(kept: Sequence[Kept]) -> list[Turn]:
    """The kept words in their roles, in time order, verbatim; nothing added."""
    out = []
    for k in sorted(kept, key=lambda k: k.exchange.lead.sequence):
        if k.his:
            out.append(Turn(text=k.exchange.lead.content, hers=False))
        if k.hers and k.exchange.reply is not None:
            out.append(Turn(text=k.exchange.reply.content, hers=True))
    return out


def select(candidates: Sequence[Exchange], fits: Callable[[list[Turn]], bool]) -> tuple[list[Kept], dict]:
    """Rule B (FB.1). Returns the kept exchanges in time order and a record per candidate.

    The record is a DIAGNOSTIC for the caller's log (`Orchestrator.last_carry`): nothing reads it
    to decide anything."""
    state = {e.lead.sequence: Kept(e, True, e.reply is not None) for e in candidates}
    lowest_first = list(reversed(order(candidates)))
    current = lambda: turns_of(list(state.values()))   # noqa: E731
    replies_dropped, his_dropped = [], []
    for e in lowest_first:
        if fits(current()):
            break
        k = state[e.lead.sequence]
        if k.hers:
            state[e.lead.sequence] = Kept(e, k.his, False)
            replies_dropped.append(e.lead.sequence)
    for e in lowest_first:
        if fits(current()):
            break
        state[e.lead.sequence] = Kept(e, False, False)
        his_dropped.append(e.lead.sequence)
    kept = [k for k in sorted(state.values(), key=lambda k: k.exchange.lead.sequence) if k.his or k.hers]
    record = {
        "carried": [k.exchange.lead.sequence for k in kept if k.his],
        "replies_dropped": replies_dropped,
        "his_dropped": his_dropped,
        "budget_bound": bool(replies_dropped or his_dropped),
    }
    return kept, record


def predicted(items: Sequence[MemoryItem], fits_with_room: Callable[[list[Turn], int], bool],
              count: Callable[[str], int]) -> list[Turn]:
    """LL.6's prediction with B: the carry the next conversation will most likely use, chosen as it
    will be, with room left for his first words. The room is the token COUNT of his longest earlier
    line (`count`), a number from her memory, never text. Called after the D2 exit, when the
    exchanges are final."""
    room = max((count(i.content) for i in items if i.origin is Origin.LEAD), default=0)
    kept, _ = select(exchanges(items, before=len(items)), lambda trial: fits_with_room(trial, room))
    return turns_of(kept)
