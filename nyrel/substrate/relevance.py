"""Which memories a thought is given (ruling D6).

Before the revision a thought read the last six items it was handed — `retrieved[-6:]`, a count
nobody derived. D6 replaces the count: she is given the memories that are RELEVANT, by
relevance, until relevance falls to the noise floor — the relevance that unrelated items have.

**Relevance** is likeness by meaning and feeling (D1): the content vectors' similarity and her
read reactions' similarity, counting equally, through the falloff `exp(-d / eps)` that EAL
matching and measured self-reference also use, so "similar" means one thing throughout. It is taken against a
CUE: the newest memory, the last thing she heard, said or thought. A thought has no incoming
sentence, so what it follows from is what was last on her mind. (An interpretation of D6,
recorded in `artifacts/revision_2026_09/ASSESSMENT_2.md`.)

**The floor is measured, not chosen** — `config.RELEVANCE_NOISE_FLOORS`, one per content
encoder, from `artifacts/revision_2026_09/s4_noise_floor.py`: the largest relevance reached
between sentences written to be unrelated. An item whose score is inside the range unrelated items occupy cannot
be told from noise, so it is not surfaced.

**It is a boundary, and an unavoidable one.** A memory is in a prompt or it is not; there is no
half-surfaced item. The project's rule for a boundary that cannot be a gradient is that it be
derived by measurement and marked provisional, which is what the floor is. Nothing here deletes
or down-weights a memory: an item below the floor stays in the store with its weight, and
surfaces the moment a cue resembles it.

**Order: least relevant first — and since 2026-10-13 that order reaches no prompt.** It was
chosen so that, when a full context made the reasoner drop the first items in the list (D2),
the least relevant left first and the most relevant sat nearest her next words. Thinking is
now one stream of her own lines in the order she WROTE them (B1, ruled for production), so the
orchestrator re-orders what this module returns and only the membership — above the floor or
not — still acts. The ordering is kept as the function's documented result; whether relevance
order or time order belonged in a prompt was open question 9, and the ruling settles it for
thinking by removing the choice.
"""

from __future__ import annotations

import math
from typing import Sequence

from nyrel import config
from nyrel.substrate.items import MemoryItem
from nyrel.substrate.weighting import sparse_cosine_distance


def content_kernel(
    a: Sequence[tuple[int, float]],
    b: Sequence[tuple[int, float]],
    scale: float = config.EAL_DBSCAN_EPS,
) -> float:
    """Meaning-similarity of two stored content vectors, in (0, 1]: `exp(-d / scale)`."""
    return math.exp(-sparse_cosine_distance(a, b) / scale)


def signature_kernel(a: MemoryItem, b: MemoryItem, scale: float = config.EAL_DBSCAN_EPS) -> float:
    """How alike two memories are by MEANING AND FEELING (D1), in (0, 1].

    Similarity is the mean of two cosines, counting equally: content against content (the
    content encoder), and her read reaction to one against her read reaction to the other —
    the form measured on the 1.1 set, where it tells a rewording from an opposite. When
    either memory has no reading (her spoken replies; a failed reading) the reaction says
    nothing and the content stands alone: absence is left out, not filled in.
    """
    return _likeness(a.content_vector, a.reaction, b.content_vector, b.reaction, scale)


def _likeness(content_a, reaction_a, content_b, reaction_b, scale: float) -> float:
    """`signature_kernel` on the two things it reads — so words not yet written can be asked
    about by exactly the measure stored memories are compared with."""
    similarity = 1.0 - sparse_cosine_distance(content_a, content_b)
    if reaction_a is not None and reaction_b is not None:
        ra, rb = reaction_a.to_array(), reaction_b.to_array()
        norm = float(math.sqrt(float(ra @ ra) * float(rb @ rb)))
        similarity = (similarity + (float(ra @ rb) / norm if norm else 0.0)) / 2.0
    return math.exp(-(1.0 - similarity) / scale)


def held(
    content_vector: Sequence[tuple[int, float]],
    reaction,
    items: Sequence[MemoryItem],
    scale: float = config.EAL_DBSCAN_EPS,
) -> float:
    """B4: familiarity strength — "have I held this?" — as her MEMORY MATCH, in [0, 1].

    The likeness, by meaning and feeling, of the closest memory she holds to these words
    (`content_vector`, and her read `reaction` to them, or None when they were not read). The
    closest one, not a mean: whether she has met something is answered by the nearest
    memory, not diluted by every unrelated one — the reasoning `matching.blend` gives for
    match strength. Words she holds exactly score 1.0; with no memory at all the answer is
    0.0, the limit of "nothing resembles it" and not a default.

    **This is the only familiarity there is.** The model's own likelihood of a text is never
    read here or anywhere on a path that decides something (B4): it stays a diagnostic, and
    for the voice, a delivery cue.

    Why not Q1's match strength `c` (`AppliedEmotion.confidence`): that match also compares
    the SITUATION — her emotion and the loudness at the time. Measured in the first stream
    run (2026-10-03): a pass repeating the previous one word for word matched at only 0.62,
    because her mood had moved. "Have I held this?" is a question about the words and how
    they felt, so it is asked without the situation.

    Consumed by `Orchestrator._write`, for B3's "how new is this write" (`1 - held`).
    """
    best = max((_likeness(content_vector, reaction, item.content_vector, item.reaction, scale)
                for item in items), default=0.0)
    # A cosine of two identical vectors can round to a hair over 1, which makes the kernel a
    # hair over 1. That is arithmetic, not a wrong measure, so it reads as exactly held;
    # anything further over is a real error and is refused, not folded in.
    if best > 1.0:
        if best > 1.0 + 1e-9:
            raise ValueError(f"a memory match of {best} is not a rounding error; refused")
        best = 1.0
    return best


def relevance_to_newest(items: Sequence[MemoryItem]) -> list[float]:
    """Each item's relevance to the newest one — what was last on her mind.

    The newest item is the cue and scores 1.0 against itself (unless it has no content, in
    which case nothing resembles anything). Empty for an empty store: with no memory there is
    no cue, and a first thought begins from nothing.
    """
    if not items:
        return []
    cue = items[-1]
    return [signature_kernel(item, cue) for item in items]


def above_floor(
    items: Sequence[MemoryItem],
    scores: Sequence[float],
    floor: float = config.RELEVANCE_NOISE_FLOOR,
) -> list[MemoryItem]:
    """The items whose score stands above the noise floor, least relevant first.

    `scores` is one value per item, in the same order. They are relevance, or relevance
    blended toward something else by a caller that biases retrieval (7DS under drift, silence
    pressure) — biasing what surfaces is those mechanisms' whole job, and this function does
    not ask which it was. `floor` is the measured floor of the content encoder in use
    (`config.RELEVANCE_NOISE_FLOORS`). The sort is stable, so equal scores keep the order
    they were written in.
    """
    if len(items) != len(scores):
        raise ValueError(f"{len(items)} items but {len(scores)} scores")
    ranked = sorted(
        ((score, index) for index, score in enumerate(scores) if score > floor),
    )
    return [items[index] for _, index in ranked]
