"""Items written into the entangled substrate (§7)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import Enum

from nyrel.emotion.pad import PADCoordinate


class Origin(Enum):
    """Who produced a write — KNOWN SOURCE, which R3 uses to give each item its role.

    Provenance metadata, not a computed quantity: which component ran is a fact about the
    system, not a continuous value snapped to a label. After R8 it no longer touches an
    item's weight at all; its only consumer is role assignment (the lead's words in the
    other-person turn, hers in her own).

    Genesis writes carry EAL_MONOLOGUE: under R1 and R7 a genesis pass is her thinking
    (Micro-AI #3), not a reply. Before the revision they carried EAL_CONVERSATIONAL on the
    ground that §6 Phase 0 routed genesis through Micro-AI #2 — an interpretation recorded in
    the revision assessment.
    """

    LEAD = "lead"
    """The lead's own words, as heard (R4). Replaces Micro-AI #1's summary, which R1 removed."""

    EAL_CONVERSATIONAL = "eal_conversational"
    """Micro-AI #2 — her replies to the lead."""

    EAL_MONOLOGUE = "eal_monologue"
    """Micro-AI #3 — her thinking: genesis, silence, idle."""

    @property
    def hers(self) -> bool:
        """Whether these are her own words. The single place source becomes role."""
        return self is not Origin.LEAD


@dataclass(frozen=True, slots=True)
class MemoryItem:
    """One item in the substrate.

    Frozen: §6 requires that nothing written is later held back or discarded,
    including partial genesis passes, so items are append-only and immutable
    once written.
    """

    content: str
    """Exactly what was said or thought. For the lead, the words as heard, unedited — the
    name included if spoken (R4); for her, her own words. Never a summary: R1 removed the
    summariser, whose output used to be stored here in place of the lead's words."""

    pad: PADCoordinate
    """The emotional coordinate in effect when this was written."""

    self_referentiality: float
    """Continuous 0-1 position across the transition wall (§7).

    Not a category and not a threshold flag. A single item can read high on
    both the general and self-referential dimensions at once; retrieval weights
    by this value rather than filtering on it.

    Since R8 this is THE WEIGHT: how much the moment changed her (the QC delta at
    storage), and nothing else. It is one of two separately measured values an item
    carries (D3); the other is `self_reference` below. Neither feeds the other's
    stored value, and no constant mixes them.
    """

    self_reference: float | None
    """Measured self-reference at storage — or None, meaning NO EVIDENCE (R6, D3).

    How much this item's words resembled the memories on her own side of the wall when it
    was written: `substrate.weighting.measured_self_reference`, a similarity-weighted mean,
    so it lies in [0, 1]. Stored separately from the weight above and never combined with it
    (D3): the weight says how much the moment moved her, this says what the words were like.

    None when there was nothing to measure against — the first item ever written has no
    memory to resemble. None is absence, not zero: zero would claim "entirely about the
    world", which an empty store cannot know.

    Consumer: the ESVC match signature's self-reference slot (`eal.encoding.encode_item`),
    where a live situation carries the same measured quantity, so the slot compares like
    with like. Before D3 stored items put their weight there instead.
    """

    reaction: PADCoordinate | None
    """Her read reaction to these words when they were taken in — or None, NOT READ (Q1, D1).

    Read from her own activations with no vector applied (`Reasoner.react`): pleasure,
    arousal, dominance in pole units, where an axis's two poles read -1 and +1. It is a
    READING, not a coordinate of her state, so it is not bounded to the PAD range and the
    store does not refuse one that passes a pole. `pad` above is what she felt (decided by
    EAL, bounded); this is what the words themselves evoked.

    None when nothing was read: no reader, a refused reading, or her own spoken reply, which
    is not read (nothing decides on it, and reading it would hold the voice up). Absence is
    represented, never filled in.

    Consumer: the match signature's reaction block (`eal.encoding`), D1(b) — two situations
    that share words but were felt oppositely are told apart by it.
    """

    content_vector: tuple[tuple[int, float], ...]
    """The item's ESVC *content* block, sparse as (index, value) pairs.

    Stored rather than recomputed because §7's self-referentiality weight has to
    see that a write changed the substrate's *content*, and a coordinate centroid
    provably cannot — measured, two genesis passes emitted identical coordinates
    with visibly different text and the probe read zero.

    Only the content block, not the whole ESVC vector. The content block is
    stateless — nothing about it depends on what has been written so far, for
    either encoder — so storing it creates no second representation of anything. The situational block is
    normalised against each EAL instance's own measured scale and is therefore
    per-instance by design, so it stays where it is computed.

    Stored as (index, value) pairs. Under the hashing encoder that is genuinely
    sparse — a short text has a few dozen non-zero entries out of a thousand-plus,
    and storing it dense would put ~10KB of mostly zeros in the substrate per
    item. Under the embedding encoder every dimension is non-zero, so the pairs
    carry all of them (384 for the MiniLM encoder §18.75 measured; 768 for the
    nli-mpnet encoder production runs on): §18.75 measured stored values per item going 11 to
    384, a 35x increase on top of §18.50's already-unbounded growth. That cost is
    accepted rather than trimmed, because every way of trimming it — keep the
    largest k, drop values below a magnitude — is a hard-coded boundary
    discarding continuous information.

    **Known ceiling (§18.15), and it is now encoder-dependent.** Under the
    hashing encoder the content block is lexical, so near-synonymous rewordings
    do not register as different content; genesis text varies substantially
    between passes so it is adequate there. The embedding encoder lifts that
    ceiling — §18.75 measured "I am tired" against "exhaustion has set in" at
    0.479 where every lexical configuration scored exactly 0.000 — but not for
    free: it costs latency, storage, and a recalibration of the clustering
    threshold.
    """

    amplitude: float | None
    """The measured loudness of the lead's speech — or None, meaning NO LOUDNESS (R8).

    Only speech that was heard has a loudness. Her thoughts (genesis, silence, idle) have none,
    and neither do her replies, whose output level is not measured. Before the revision those
    items carried a 0.05 "ambient" stand-in (config.AMBIENT_AMPLITUDE) — an authored number in
    her memory, now removed. None is absence, not zero: the ESVC comparison masks it on both
    sides rather than reading it as silence. §6's "never literally zero" still holds — nothing
    stores zero; what has no measurement stores nothing.
    """

    origin: Origin
    sequence: int
    """Monotonic write index. Orders items and drives recency weighting
    independently of wall-clock resolution."""

    timestamp: float
    """Unix time of the write. The QC Loop reconstructs the AI's sense of time
    from its own delta log (§10) rather than from this — this is for
    infrastructure-level inspection."""

    def __post_init__(self) -> None:
        if not 0.0 <= self.self_referentiality <= 1.0:
            raise ValueError(
                f"self_referentiality must be in [0, 1], got {self.self_referentiality}"
            )
        if self.self_reference is not None and not 0.0 <= self.self_reference <= 1.0:
            raise ValueError(
                f"self_reference must be in [0, 1] or None (no evidence), got {self.self_reference}"
            )
        if self.reaction is not None and not all(
                math.isfinite(value) for value in self.reaction.to_array()):
            raise ValueError(f"reaction must be three finite readings or None, got {self.reaction}")
        if self.amplitude is not None and not (math.isfinite(self.amplitude) and self.amplitude >= 0.0):
            raise ValueError(
                f"amplitude must be a finite non-negative measurement or None, got {self.amplitude}"
            )


def new_timestamp() -> float:
    return time.time()
