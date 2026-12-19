"""An EAL instance — one micro-AI's view of the substrate and its own patterns (§8).

**Instantiable, never a singleton.** §8 gives Micro-AI #2 and #3 their own
dedicated instances over the general and self-referential sides of the
substrate. Each holds its own encoder, cluster space and access tree, so the
"threeness" of the micro-AIs lives here — in separate classical-ML data — rather
than in separate model weights (§4, §12).

**The view weights, it never filters.** An instance takes a position on the
transition wall (0.0 general, 1.0 self-referential) and ingests the *whole*
store, passing each item's view weight to DBSCAN as a sample weight. Items the
view cares less about count for less toward forming a cluster core; nothing is
excluded. This is §7's permeable wall surviving into the clustering layer
instead of quietly becoming a filter at the boundary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from nyrel import config
from nyrel.eal.access_tree import AccessTree
from nyrel.eal.clustering import ClusterSpace
from nyrel.eal.encoding import ESVCEncoder
from nyrel.eal.matching import Blend, blend, novelty_emotion
from nyrel.emotion.pad import PADCoordinate, saturate
from nyrel.substrate.items import MemoryItem
from nyrel.substrate.store import Substrate


@dataclass(frozen=True)
class AppliedEmotion:
    """What EAL decided, and enough of the working to audit it."""

    pad: PADCoordinate
    confidence: float
    novelty: PADCoordinate
    pattern_emotion: PADCoordinate
    matched: Blend
    """The similarity-weighted blend over her memories (R5). Kept for auditing; nothing reads
    it in `nyrel/` — a diagnostic by decision, as the audit trail of a decision is."""

    reaction: PADCoordinate | None
    """Her read reaction to the situation (Q1), exactly as handed in — or None when there
    was no reading and her current emotion stood in for the unfamiliar share. Consumed by
    the orchestrator, which stores it on the item it writes and counts the absences."""
    novelty_share: float = 1.0
    """How much of this turn's credit belongs to newly written material.

    `1 - exp(-d / eps)` against the nearest *stored item*, so it is continuous in
    how familiar the situation is. Exactly 1.0 only when nothing is stored at
    all, which is the one case where a new item really is the whole of what this
    turn produced."""

    contributions: tuple[tuple[int, float], ...] = ()
    """(item id, share) over every memory the blend weighted, shares summing to 1.

    What §11's one-turn-late reward distributes across. Keyed to durable item
    ids, never to a cluster — see the standing rule in CLAUDE.md. Empty only
    when nothing is stored, which is the reason-from-scratch case: the caller
    attributes that turn's credit to the single item the turn newly wrote.
    """


class EALInstance:
    def __init__(
        self,
        view_position: float,
        encoder: ESVCEncoder | None = None,
        eps: float = config.EAL_DBSCAN_EPS,
        min_samples: int = config.EAL_DBSCAN_MIN_SAMPLES,
        novelty_gain: float = config.EAL_NOVELTY_AROUSAL_GAIN,
    ) -> None:
        if not 0.0 <= view_position <= 1.0:
            raise ValueError(f"view position must be in [0, 1], got {view_position}")
        self._view_position = view_position
        self._encoder = encoder or ESVCEncoder()
        # ESVC vectors: the trailing situational block is compared over what both have.
        self._space = ClusterSpace(eps=eps, min_samples=min_samples,
                                   situational=config.ESVC_SITUATIONAL_DIMENSIONS,
                                   reaction=config.ESVC_REACTION_DIMENSIONS)
        self._novelty_gain = novelty_gain
        self._tree = AccessTree(None)
        self._tree_revision = -1
        self._observed: set[int] = set()

    @property
    def view_position(self) -> float:
        return self._view_position

    @property
    def space(self) -> ClusterSpace:
        return self._space

    @property
    def tree(self) -> AccessTree:
        """The Access Tree over current clusters — a view, never a retrieval path.

        Has no consumer inside `nyrel/`, and that is the design rather than an
        omission: §8 and §18.17 make the tree a human-readable rendering of the
        families an instance has actually developed, with matching kept on
        exhaustive nearest-centroid search. It is built lazily, so nothing pays
        for it until something displays it.
        """
        """Rebuilt on demand, and only when the cluster set has actually moved.

        Building eagerly on every write meant an agglomerative linkage per item
        ingested, which is wasted work for the common case where a point simply
        joined an existing cluster.
        """
        if self._tree_revision != self._space.revision:
            self._tree = AccessTree.build(list(self._space.clusters))
            self._tree_revision = self._space.revision
        return self._tree

    # ── Ingest ──────────────────────────────────────────────────────────────

    def view_weight(self, item: MemoryItem) -> float:
        """How much this item counts for this instance's view.

        Same agreement formula the substrate's `weighted_view` uses, so an
        instance and the store never disagree about what a view position means.
        """
        return (
            self._view_position * item.self_referentiality
            + (1.0 - self._view_position) * (1.0 - item.self_referentiality)
        )

    def observe(self, item: MemoryItem) -> int | None:
        """Observe one item. Returns None if it was already observed.

        Idempotent by item id: re-observing cannot double-count an item into a
        cluster, which would inflate its weight and its share of any credit.
        """
        if item.sequence in self._observed:
            return None
        self._observed.add(item.sequence)
        return self._space.add(
            self._encoder.encode_item(item),
            item.pad,
            item_id=item.sequence,
            sample_weight=self.view_weight(item),
        )

    def ingest(self, substrate: Substrate) -> None:
        """Observe every item in the store, weighted by this instance's view.

        A union by item id rather than an append, so calling it repeatedly as
        the store grows adds only what is new. The alternative was an
        undocumented usage constraint that would have resurfaced as a
        duplicate-weight bug once an orchestration layer called it on a loop.
        """
        for item, _ in substrate.weighted_view(self._view_position):
            self.observe(item)

    # ── Decide ──────────────────────────────────────────────────────────────

    def decide(
        self,
        content: str,
        current_emotion: PADCoordinate,
        amplitude: float | None,
        self_referentiality: float | None,
        balances: Mapping[int, float] | None = None,
        balance_scale: float = 0.0,
        arousal_bias: float = 0.0,
        *,
        reaction: PADCoordinate | None,
        variation: PADCoordinate | None,
    ) -> AppliedEmotion:
        """Apply an emotion to a situation (§8's two-path structure, continuously).

        **Q1 — a blend, no switch.** With `c` the match strength (how close the most similar
        memory is):

            emotion = saturate( c * M  +  (1 - c) * (N + variation)  +  loudness )      read
            emotion = saturate( c * M  +  (1 - c) * (mood + variation + reflex)  +  loudness )   not read

        * `M` — what her memory says: R5's similarity-weighted blend. Weight `c`.
        * `N` — her reaction to the situation, READ from her own activations with no vector
          applied (`reaction`). Weight `1 - c`, the novelty. When there is no reading
          (`reaction` is None) her current emotion stands in, which is exactly the path this
          method had before Q1 — "reflexes and randomness", as the ruling asks for a failed
          reading. The caller counts those.
        * reflex — unfamiliarity raises arousal (§8's orienting response). **Only when there
          is no reading (B5).** Loudness raises arousal whether or not the situation is
          familiar and whether or not it was read (§15): it is a separate heard quantity the
          text reading cannot contain.
        * `variation` — her temperament (drawn once at birth) plus the moment's variation,
          already drawn by the caller and summed; None when no magnitude has been set. It
          sits on the novel side, so it is weighted by `1 - c` too: "randomness weighted by
          uncertainty", with uncertainty taken as novelty, the one measured uncertainty
          there is. No random number is drawn here: this layer stays deterministic.

        Both are keyword-only and have no default, so a caller always says whether there
        was a reading and whether there is a variation; neither can be left out by accident.

        The situation encodes through the same path a stored item does, so the
        match is a comparison within one space rather than across two. For the
        lead's words, `content` is the sentence as heard (R5) — not a summary.

        `amplitude` is None for anything not heard (R8) and `self_referentiality`
        is None when there is no evidence (R6: no memory to measure it against).
        Either is then ABSENT from the comparison rather than filled in. When
        present, `self_referentiality` is the measured value from
        `substrate.weighting.measured_self_reference`, which lives on the scale
        stored items carry because it is a weighted mean of their weights.

        The memory emotion is R5's similarity-weighted blend over every stored
        item (`matching.blend`), not the nearest cluster's.

        `balances` and `balance_scale` carry the reward ledger's per-item
        standing, which stretches or shrinks the matched pattern's effective
        radius (§8's trust radius). They are passed as plain data rather than as
        a ledger object so that this layer does not depend on the reward layer
        above it.

        `arousal_bias` is a pre-saturate additive arousal term — §15's RER
        amplitude reflex, handed in by the orchestrator. It enters here, before
        the single `saturate` below, for the same reason the novelty emotion
        does: §8's orienting response and §15's amplitude spike are one
        mechanism (see `seed.py`), and a coordinate is produced and bounded
        exactly once. `0.0` is a true identity — with no bias `applied` is
        exactly `saturate` of the blend, unchanged. Added after the blend and
        unscaled by match confidence, because a loud sound raises arousal
        whether or not the situation is familiar.
        """
        # The situation's signature carries her read reaction too (D1(b)): matching is by
        # meaning AND feeling. Absent when nothing was read.
        vector = self._encoder.encode(
            content, current_emotion, amplitude, self_referentiality, reaction, update=False
        )
        found = blend(self._space, vector, balances, balance_scale)

        # The unfamiliar share's level: her read reaction, or her current emotion standing
        # in when nothing was read. Temperament and moment variation ride on it.
        level = reaction if reaction is not None else current_emotion
        if variation is not None:
            level = level + variation
        # B5 (2026-10-02): the orienting reflex is added only when there is NO reading. A
        # reading already is her reaction to the unfamiliar thing, arousal included, so the
        # reflex on top of it counted the same unfamiliarity twice — measured, 30 of 40
        # battery samples were steered with an axis beyond 0.9 (§18.131). Presence against
        # absence of a reading, the distinction this method already makes one line above;
        # no value is compared with anything.
        novelty = (level if reaction is not None
                   else novelty_emotion(level, found.confidence, self._novelty_gain))

        # With nothing stored there is no remembered emotion to blend from. The current
        # coordinate stands in, and at zero confidence the blend weight on this side is
        # exactly zero — so the choice is mathematically inert rather than an authored
        # default that could leak into the result.
        pattern_emotion = found.emotion if found.emotion is not None else current_emotion

        blended = pattern_emotion.blend(novelty, 1.0 - found.confidence)
        applied = saturate(
            PADCoordinate(
                blended.pleasure,
                blended.arousal + arousal_bias,
                blended.dominance,
            )
        )

        return AppliedEmotion(
            pad=applied,
            confidence=found.confidence,
            novelty=novelty,
            pattern_emotion=pattern_emotion,
            matched=found,
            reaction=reaction,
            # How much of this turn is genuinely new: one minus the proximity of the most
            # similar memory, without trust. Exactly 1.0 with nothing stored (the limit).
            novelty_share=1.0 - math.exp(-found.nearest_distance / self._space.eps),
            contributions=found.contributions,
        )
