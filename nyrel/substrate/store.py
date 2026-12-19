"""The entangled memory and personality substrate (§7).

§7 lists four elements — long-term memory, main emotional pattern,
self-referential memory, self-referential emotion — and is explicit that they
are one entangled substrate rather than hard-separated silos. That shape is
implemented here as:

* **One item store**, holding both long-term and self-referential memory. There
  is no second store and no bridge between stores. Each item carries a
  continuous self-referentiality weight, and reads *weight* by it rather than
  filtering on it, so the transition wall stays permeable in the code and not
  just in the prose (see `weighted_view`).
* **Two emotional coordinates**, the main emotional pattern and the
  self-referential emotion. These are §7's elements 2 and 4, and they are
  distinct because §6 Phase 1 has the self-referential side updating in
  parallel with the conversational side, and §8 gives Micro-AI #2 and #3 their
  own dedicated EAL instances over the general and self-referential sides
  respectively. Holding two coordinates is not a discretisation — each is the
  same continuous PAD representation, and the entanglement lives in the shared
  item space both sides read through, not in collapsing them into one point.

The store starts genuinely empty (§15). Nothing here seeds memories, opinions,
preferences, or cluster data, not even as a placeholder — personality-defining
content is earned through real genesis and real conversation. §15's RER-only
fabricated seed and jittered starting coordinate are applied at genesis by a
separate component, not baked in here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np

from nyrel import config
from nyrel.emotion import pad as pad_module
from nyrel.emotion.pad import NEUTRAL, PADCoordinate
from nyrel.substrate.items import MemoryItem, Origin, new_timestamp


CONTENT_SIGNATURE_DIMENSIONS = 8
"""Width of the folded content signature carried in the state vector.

A deterministic linear projection of the item content vectors — bucket `j` sums
every content dimension whose index is congruent to `j`. It is a *projection of*
the ESVC content block, not a second encoding of the text, so the standing rule
against two representations of one quantity holds. Eight buckets is enough to
register that content changed, which is all the state vector needs from it;
matching still uses the full vector.
"""

STATE_DIMENSIONS = 4 * 3 + 1 + 1 + CONTENT_SIGNATURE_DIMENSIONS
"""Four PAD coordinates, the self-referentiality mean, the newness total (B3), and the
content signature. 22 since B3 (2026-10-02); it was 21. A delta log written before B3 has 21
components per entry and must not be continued under this definition."""


@dataclass(frozen=True, slots=True)
class SubstrateSnapshot:
    """The memory-emotion state at one instant, as the QC Loop's delta sees it (§10).

    The state spans both sides, emotional and store-side, rather than being the
    PAD coordinate alone. §10's delta floor depends partly on Micro-AI #3
    continuing to write to the self-referential store even at rest; if state
    were PAD-only those writes would not move the delta and that floor would not
    exist.

    Components are reported **raw and un-normalised**. §10 calls for each to be
    normalised against its own measured scale so that a memory-side and an
    emotion-side change are commensurable, and that scale is a measured quantity
    the QC layer maintains — so normalisation belongs there, on the measuring
    side, not here.

    **`content_signature` is what makes a write visible before it is weighted.**
    The other store-side components are *view*-weighted, so they depend on the
    self-referentiality weight — the very quantity being computed when a write is
    probed — and cannot be used to compute it without circularity. The signature
    depends only on the *text* being written, so it can be projected forward for
    a pending item (see `projected_snapshot`) with no circularity at all.

    An earlier attempt used a coordinate centroid here and was falsified by
    measurement: two genesis passes emitted the identical coordinate with
    visibly different text, so a coordinate centroid moved by nothing and the
    probe read zero. Right location, wrong material — the question "did the
    substrate change" has to be answered by something that reads the content.

    **Every component is content-bearing, deliberately.** A plain item count was
    considered and rejected: it would contribute a fixed increment per write
    regardless of what was written, and §10's delta log is meant to be evidence
    of experience rather than of bookkeeping. The nonzero floor is supposed to
    come from ambient amplitude and from what Micro-AI #3 actually writes. If
    the floor turns out not to survive without a content-blind term, that is a
    finding to report, not a reason to reinstate one.

    **§18.88 is that finding, and this is its resolution.** The cumulative mass
    was the content-blind term arriving through a different door: against the
    real model the per-item weight saturates near 0.50, so the sum grew by a
    near-constant increment per write regardless of what was written — a plain
    item count in all but name. Once content and PAD settled it was the only
    term still moving, and a delta dominated by a non-decaying term pins the
    convergence ratio at exactly `1/k`, which no value of `k` below 1.0 can
    fix. The state vector now carries the *mean* instead; see
    `self_referentiality_mean`.
    """

    main_emotion: PADCoordinate
    self_referential_emotion: PADCoordinate
    self_referential_centroid: PADCoordinate
    general_centroid: PADCoordinate

    self_referentiality_mean: float
    """Mean self-referentiality across stored items — the state vector's reading
    of the same data the mass carries, in a bounded shape (§18.88).

    **Mean rather than sum, and the distinction is the whole point.** The sum
    answers "how much have I written" and is unbounded: it rises by roughly the
    resting per-item weight on every write, forever, whether or not anything
    about the instance has changed. The mean answers "how self-focused is what I
    hold" — it settles when the *character* of what the instance writes settles,
    and it moves again when that character changes. Its step is
    `(w_new - mean) / n`, so it decays as the store grows while a genuine shift
    in what is being written still registers.

    **Same shape the consolidation accumulator already uses** (see
    `reward/plasticity.py`): the unbounded quantity is kept where it is earned
    and a bounded reading of it is what everything else reads. The mass itself
    is untouched — items still carry their own weights and the sum is still
    reported below; only what the *delta* measures has changed.

    Zero for an empty store: the mean of nothing is not a threshold being
    applied but the absence of any items to average, and it falls out of the
    same guard `content_signature` and `pad.weighted_mean` already use.
    """

    content_signature: np.ndarray

    newness: float
    """B3 (2026-10-02): the running total of how new each write was — `1 - held`, her memory
    match for the words at the moment they were written (`substrate.relevance.held`).

    In the state vector, so a pass's delta carries the newness of what that pass wrote: about
    0 for words she already holds, about 1 for words unlike anything she holds. Before B3 a
    genesis delta fell 3 → 0.6 → 0.2 → 0.1 whatever she wrote (the store averages move as
    1/n), so settling said nothing about her; with this term a delta stays up for as long as
    she keeps writing something new.

    **A total, and that is not §18.88's mistake repeated.** The cumulative mass was removed
    from this vector because its step was near-constant whatever was written — an item count
    in all but name. This step is zero when she writes what she holds. It is unbounded as
    the mass was, and for the same reason nothing reads the total itself: only its change
    over a pass is ever used.

    Enters the raw delta at its own size, with no weight against the other components: the
    ruling gives none. What share of a delta it makes up is measured, not chosen
    (`artifacts/revision_2026_09/b3_replay.json`).
    """

    self_referentiality_mass: float
    """Cumulative sum of item self-referentiality — kept, and deliberately **not**
    in the state vector since §18.88.

    Retained because it is a real earned quantity and the honest answer to "how
    much self-referential material has this instance accumulated", which the
    mean cannot answer. Reported as a diagnostic rather than measured: nothing in
    `nyrel/` reads it on a computational path, and `test_store.py` asserts it so
    that "diagnostic" is a decision rather than a description applied afterwards.
    """

    def to_array(self) -> np.ndarray:
        """Flatten to the raw state vector, `STATE_DIMENSIONS` long.

        Index 12 carries `self_referentiality_mean`, not the mass — see that
        field and §18.88 for why. Index 13 carries `newness` (B3). The content
        signature stays the tail, which is where `qc.delta.content_moved` reads it.
        """
        return np.concatenate(
            [
                self.main_emotion.to_array(),
                self.self_referential_emotion.to_array(),
                self.self_referential_centroid.to_array(),
                self.general_centroid.to_array(),
                [self.self_referentiality_mean],
                [self.newness],
                self.content_signature,
            ]
        )


def _entering(coordinate: PADCoordinate, crossing: str) -> PADCoordinate:
    """Refuse a coordinate crossing into the store outside the PAD range.

    **The boundary, not the type.** `PADCoordinate` is deliberately used for
    three different things: bounded points, displacement vectors, and the
    unbounded accumulator consolidation keeps internally and exposes only
    through `saturate`. Measured, ordinary consolidation constructs
    intermediates at 1.917 from inputs that are themselves in range -- a
    difference of two legal coordinates is legally out of range. A guard on the
    type would refuse those, so the check belongs where a coordinate stops being
    an intermediate and becomes part of what the instance is.

    **Refuses, never clamps.** Clamping is the hard boundary this project
    forbids, and it would also destroy the evidence: an out-of-range value
    arriving here means something upstream is wrong, and folding it to the limit
    would leave a plausible-looking coordinate where a defect had been --
    exactly the failure §18.24 records for the emission seam.

    Everything reaching this point has already passed through something that
    bounds it: decided emotions and consolidation through `saturate`, the starting
    coordinate through its small jitter (before R7, model emissions through the since-removed
    `parse_emission`). So a violation
    here is a real bug rather than an expected edge, and there is nothing
    legitimate for it to reject.
    """
    for axis, value in (
        ("pleasure", coordinate.pleasure),
        ("arousal", coordinate.arousal),
        ("dominance", coordinate.dominance),
    ):
        if not -config.PAD_AXIS_MAX <= value <= config.PAD_AXIS_MAX:
            raise ValueError(
                f"{axis} {value!r} is outside the PAD range "
                f"[-{config.PAD_AXIS_MAX}, {config.PAD_AXIS_MAX}] and was "
                f"refused entering the substrate via {crossing}. Refused rather "
                f"than clamped: clamping would leave a plausible coordinate "
                f"where a defect is, and everything reaching here has already "
                f"been bounded upstream."
            )
    return coordinate


class Substrate:
    """The single entangled store. Append-only for items; emotional coordinates
    are replaced rather than mutated.

    Five paths carry a coordinate across this boundary and all five are guarded:
    this constructor, both emotional-state setters, `write`, and
    `append_existing`. The last two matter as much as the others -- one is the
    load-from-disk path, so a store written before the guard existed, or
    corrupted since, is refused rather than silently trusted.
    """

    def __init__(
        self,
        main_emotion: PADCoordinate = NEUTRAL,
        self_referential_emotion: PADCoordinate = NEUTRAL,
        recency_halflife: float = config.STATE_RECENCY_HALFLIFE,
        newness: float = 0.0,
    ) -> None:
        """`newness` is the total carried by a store loaded from disk; an empty store has
        written nothing, so its total is 0.0 as a fact rather than as a default."""
        if recency_halflife <= 0.0:
            raise ValueError(f"recency_halflife must be positive, got {recency_halflife}")
        if not (np.isfinite(newness) and newness >= 0.0):
            raise ValueError(f"the newness total must be finite and non-negative, got {newness}")
        self._items: list[MemoryItem] = []
        self._main_emotion = _entering(main_emotion, "Substrate(main_emotion=)")
        self._self_referential_emotion = _entering(
            self_referential_emotion, "Substrate(self_referential_emotion=)"
        )
        self._recency_halflife = recency_halflife
        self._newness = float(newness)

    # ── How new each write was (B3) ─────────────────────────────────────────

    @property
    def newness(self) -> float:
        """The running total of how new each write was. See `SubstrateSnapshot.newness`."""
        return self._newness

    def add_newness(self, value: float) -> None:
        """Count one write's newness, `1 - held`, into the total.

        Validated, never coerced: it is one minus a similarity kernel, so it lies in [0, 1],
        and a value outside that means the measure upstream is wrong. Folding it into range
        would hide that."""
        if not (np.isfinite(value) and 0.0 <= value <= 1.0):
            raise ValueError(f"a write's newness must lie in [0, 1], got {value}; refused, not clamped")
        self._newness += float(value)

    # ── Emotional coordinates (§7 elements 2 and 4) ─────────────────────────

    @property
    def main_emotion(self) -> PADCoordinate:
        """Main emotional pattern — Micro-AI #2's side."""
        return self._main_emotion

    @main_emotion.setter
    def main_emotion(self, coordinate: PADCoordinate) -> None:
        self._main_emotion = _entering(coordinate, "main_emotion")

    @property
    def self_referential_emotion(self) -> PADCoordinate:
        """Self-referential emotion — Micro-AI #3's side, and genesis's."""
        return self._self_referential_emotion

    @self_referential_emotion.setter
    def self_referential_emotion(self, coordinate: PADCoordinate) -> None:
        self._self_referential_emotion = _entering(
            coordinate, "self_referential_emotion"
        )

    # ── Writes ──────────────────────────────────────────────────────────────

    def write(
        self,
        content: str,
        pad: PADCoordinate,
        self_referentiality: float,
        origin: Origin,
        amplitude: float | None,
        content_vector: tuple[tuple[int, float], ...] = (),
        *,
        self_reference: float | None,
        reaction: PADCoordinate | None,
    ) -> MemoryItem:
        """Append an item and return it.

        Sequence numbers are assigned here so ordering stays authoritative to
        the store. Writes are incremental and immediate by design — §6 requires
        that partial genesis passes survive an interruption, which rules out
        batching writes until a turn or a convergence completes.

        `self_reference` is the item's measured self-reference, or None for no
        evidence (D3). Keyword-only and deliberately without a default: a caller
        has to say which, so "no evidence" is always a statement and never an
        omission — the fixture rule in CLAUDE.md, applied at the signature.
        `reaction` is her read reaction to the words, or None when nothing was
        read (Q1); stated by every caller for the same reason. It is a reading,
        not her state, so it does not pass the PAD-range guard a coordinate does.
        """
        item = MemoryItem(
            content=content,
            pad=_entering(pad, "write"),
            self_referentiality=self_referentiality,
            self_reference=self_reference,
            reaction=reaction,
            content_vector=content_vector,
            origin=origin,
            amplitude=amplitude,
            sequence=len(self._items),
            timestamp=new_timestamp(),
        )
        self._items.append(item)
        return item

    def append_existing(self, item: MemoryItem) -> None:
        """Re-append an already-constructed item, for load-from-disk only.

        Preserves the original sequence number instead of assigning a new one.
        """
        if item.sequence != len(self._items):
            raise ValueError(
                f"item sequence {item.sequence} does not continue store of "
                f"length {len(self._items)}"
            )
        _entering(item.pad, "append_existing")
        self._items.append(item)

    # ── Reads ───────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[MemoryItem]:
        return iter(self._items)

    @property
    def items(self) -> tuple[MemoryItem, ...]:
        return tuple(self._items)

    def weighted_view(self, self_referential: float) -> list[tuple[MemoryItem, float]]:
        """Every item paired with its relevance weight for a view position.

        `self_referential` places the reader on the transition wall: 0.0 is a
        fully general view (Micro-AI #2's), 1.0 fully self-referential
        (Micro-AI #3's), and anything between is a legitimate position rather
        than a rounding error.

        Nothing is excluded. A view returns the whole store with weights, never
        a filtered subset — filtering on a threshold would reintroduce exactly
        the hard boundary the continuous weight exists to avoid. Retrieval that
        needs a shortlist should rank by these weights and take from the top,
        which keeps the cut a property of the caller's budget rather than of
        the substrate.
        """
        if not 0.0 <= self_referential <= 1.0:
            raise ValueError(
                f"view position must be in [0, 1], got {self_referential}"
            )
        return [
            (
                item,
                self_referential * item.self_referentiality
                + (1.0 - self_referential) * (1.0 - item.self_referentiality),
            )
            for item in self._items
        ]

    def recency_weights(self) -> np.ndarray:
        """Exponential recency weight per item, newest weighted 1.0.

        See `config.STATE_RECENCY_HALFLIFE` for why the state aggregate is
        recency-weighted rather than all-time.
        """
        if not self._items:
            return np.zeros(0, dtype=float)
        newest = len(self._items) - 1
        ages = np.array([newest - item.sequence for item in self._items], dtype=float)
        return np.power(0.5, ages / self._recency_halflife)

    def centroid(self, self_referential: float) -> PADCoordinate:
        """Recency-weighted PAD centroid of the store as seen from a view position."""
        view = self.weighted_view(self_referential)
        recency = self.recency_weights()
        return pad_module.weighted_mean(
            (item.pad for item, _ in view),
            (view_weight * r for (_, view_weight), r in zip(view, recency)),
        )

    def content_signature(
        self, pending: tuple[tuple[int, float], ...] | None = None
    ) -> np.ndarray:
        """Recency-weighted, folded projection of the stored content vectors.

        Weight-independent by construction, which is what lets a *pending* write
        be folded in before its own weight exists. `pending` projects the
        signature forward as though that content had just been written, at the
        newest item's recency weight.
        """
        vectors = [item.content_vector for item in self._items]
        weights = list(self.recency_weights())
        if pending is not None:
            vectors.append(pending)
            weights.append(1.0)          # the newest item, by definition

        signature = np.zeros(CONTENT_SIGNATURE_DIMENSIONS, dtype=float)
        total = sum(weights)
        if total == 0.0:
            return signature
        for vector, weight in zip(vectors, weights):
            for index, value in vector:
                signature[index % CONTENT_SIGNATURE_DIMENSIONS] += value * weight
        return signature / total

    def projected_snapshot(
        self, pending: tuple[tuple[int, float], ...], *, newness: float
    ) -> SubstrateSnapshot:
        """The state as it will be once `pending` is written, minus what depends
        on the write's own weight.

        `newness` is the pending write's own newness (`1 - held`, B3), projected forward
        with its content for the same reason: it depends on the words alone, not on the
        weight being computed, so including it is not circular. A write of something she
        does not hold therefore changes her more than a write of something she does, and
        its weight says so. Keyword-only and without a default: the caller states it.

        §7's weight asks how much the substrate changed because of this write.
        Measuring it against a snapshot taken *before* the write answers a
        narrower question — how much the emotional coordinate moved — and a
        write adding genuinely new content while the coordinate holds still
        reads as zero. Projecting the content centroid forward asks the right
        question without circularity: the view-weighted components, the mean and
        the mass all still depend on the weight and are deliberately left
        unprojected.
        """
        current = self.snapshot()
        return SubstrateSnapshot(
            main_emotion=current.main_emotion,
            self_referential_emotion=current.self_referential_emotion,
            self_referential_centroid=current.self_referential_centroid,
            general_centroid=current.general_centroid,
            self_referentiality_mean=current.self_referentiality_mean,
            content_signature=self.content_signature(pending=pending),
            newness=current.newness + newness,
            self_referentiality_mass=current.self_referentiality_mass,
        )

    def snapshot(self) -> SubstrateSnapshot:
        """Capture the current memory-emotion state for a QC delta (§10)."""
        mass = float(sum(item.self_referentiality for item in self._items))
        return SubstrateSnapshot(
            main_emotion=self._main_emotion,
            self_referential_emotion=self._self_referential_emotion,
            self_referential_centroid=self.centroid(1.0),
            general_centroid=self.centroid(0.0),
            # The mean of an empty store is the absence of items to average, not
            # a threshold — the same limit `content_signature` takes at zero
            # total weight (§18.88).
            self_referentiality_mean=(
                mass / len(self._items) if self._items else 0.0
            ),
            content_signature=self.content_signature(),
            newness=self._newness,
            self_referentiality_mass=mass,
        )
