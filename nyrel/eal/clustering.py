"""DBSCAN over ESVC vectors, with an incremental assignment path (§8).

**DBSCAN, not K-means.** K-means needs the cluster count up front, which would
author how many emotional families the AI is permitted to have — the opposite of
"functional novelty is emergent, not designed in" (§17). DBSCAN discovers the
count from density, and its noise points map onto experiences that have not yet
crystallised into a reusable pattern.

**Refit cadence comes from `min_samples`, not from a clock or a counter.** The
binding constraint is not compute — a full refit at prototype scale is
milliseconds. It is that DBSCAN assigns labels in discovery order and they are
not stable across runs, while §8 requires patterns to accumulate weight from
repetition; refitting constantly would destroy the identity that weight
accumulates against. So: new points are assigned incrementally by `eps`
proximity to existing core points, points that fit nothing accumulate as
pending, and a refit fires when the pending set reaches `min_samples` — exactly
the threshold below which DBSCAN could not form a new cluster from them anyway.

**Standing lives on items, not on clusters.** An earlier version carried a
monotone per-cluster weight across refits by membership overlap. It was removed:
nothing read it, and the question it existed for — should a pattern's track
record influence matching — is answered by §8's trust radius, which reads the
signed reward ledger per item at match time. A monotone counter that nothing
consumes is precisely the shape of thing that gets wired into something later
because it happens to be there. DBSCAN's `sample_weight` is a different quantity
and stays: density is legitimately monotone.

**Known approximation.** Incremental assignment cannot see that a new point has
promoted a previously-noise point to core status, which can cascade. Only a full
refit resolves that exactly. The `min_samples` trigger bounds how long the drift
persists, and §18.14 records the case this rule genuinely cannot catch: if
points keep fitting, no refit ever fires, so clusters that should slowly split or
merge go undetected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import DBSCAN

from nyrel import config
from nyrel.emotion import pad as pad_module
from nyrel.emotion.pad import PADCoordinate


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance over the components BOTH vectors have, zero vectors maximally distant.

    A component can be absent — NaN — since the revision: loudness for her thoughts (R8) and
    self-reference with nothing to measure it against (R6). An absent component says nothing
    about similarity either way, so the comparison is made over what both vectors carry
    rather than treating absence as a value. With nothing shared, or a zero vector, there is
    no direction to compare, so the distance is the maximum rather than an error.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    shared = ~(np.isnan(a) | np.isnan(b))
    a, b = a[shared], b[shared]
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    # Non-negative by Cauchy-Schwarz; rounding can leave -2e-16 for identical vectors, which
    # DBSCAN's precomputed metric refuses. This removes rounding error from a quantity whose
    # sign is known, not a value from data that fell outside its range.
    return float(max(0.0, 1.0 - np.dot(a, b) / (norm_a * norm_b)))


def block_cosine_distance(a: np.ndarray, b: np.ndarray, situational: int,
                          reaction: int = 0) -> float:
    """ESVC distance: content, situational and reaction blocks, each unit-norm over what is SHARED.

    `reaction` is the width of the trailing read-reaction block (D1(b)); 0 means the vectors
    carry none. A block with nothing shared — a reaction that was not read on either side —
    drops out, and the distance is taken over the blocks both vectors have.

    §8 makes both blocks unit-norm so they contribute equally, with no mixing constant.
    Absence breaks that silently if handled by masking alone: the encoder normalises the
    situational block over the components a vector HAS, so a heard item's shared components
    are scaled against five values and a thought's against four, and identical content with
    identical emotion reads as different. Re-normalising the situational block over the
    components both vectors share restores the equal contribution the design asks for.
    The trailing `situational` components are the situational block.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    tail = situational + reaction
    end = len(a) - reaction

    def unit(x: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(x))
        return x / norm if norm else x

    parts_a, parts_b = [a[:-tail]], [b[:-tail]]
    for start, stop in ((len(a) - tail, end), (end, len(a))):
        block_a, block_b = a[start:stop], b[start:stop]
        shared = ~(np.isnan(block_a) | np.isnan(block_b))
        parts_a.append(unit(block_a[shared]))
        parts_b.append(unit(block_b[shared]))
    return cosine_distance(np.concatenate(parts_a), np.concatenate(parts_b))


def pairwise_distances(vectors: list[np.ndarray], distance) -> np.ndarray:
    """All pairwise distances, for DBSCAN's `metric="precomputed"`.

    DBSCAN's own cosine metric refuses NaN, so absence has to be handled before it sees the
    data. Quadratic in the number of points; at prototype scale that is milliseconds.
    """
    n = len(vectors)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            matrix[i, j] = matrix[j, i] = distance(vectors[i], vectors[j])
    return matrix


def masked_weighted_mean(vectors: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Per component, the weighted mean over the members that HAVE that component.

    A component no member has stays absent (NaN). Weights falling to zero on a component
    fall back to the unweighted mean of the members that have it, as the whole-vector mean
    already did when every weight was zero.
    """
    present = ~np.isnan(vectors)
    filled = np.where(present, vectors, 0.0)
    w = weights[:, None] * present
    total = w.sum(axis=0)
    counts = present.sum(axis=0)
    weighted = np.divide((w * filled).sum(axis=0), total, out=np.zeros(vectors.shape[1]), where=total > 0)
    plain = np.divide(filled.sum(axis=0), counts, out=np.zeros(vectors.shape[1]), where=counts > 0)
    mean = np.where(total > 0, weighted, plain)
    return np.where(counts > 0, mean, np.nan)


@dataclass
class Cluster:
    """One discovered pattern.

    `identifier` is assigned fresh at each refit and is not stable across one —
    DBSCAN's labels are not either. Nothing durable is keyed to it; standing
    lives on member items (see the module docstring).
    """

    identifier: int
    member_indices: set[int] = field(default_factory=set)
    core_indices: set[int] = field(default_factory=set)
    centroid: np.ndarray | None = None
    emotion: PADCoordinate | None = None

    def __len__(self) -> int:
        return len(self.member_indices)


class ClusterSpace:
    """Points, their clusters, and the refit machinery over them."""

    def __init__(
        self,
        eps: float = config.EAL_DBSCAN_EPS,
        min_samples: int = config.EAL_DBSCAN_MIN_SAMPLES,
        situational: int = 0,
        reaction: int = 0,
    ) -> None:
        """`situational` and `reaction` are the widths of the trailing situational and
        read-reaction blocks when the points are ESVC vectors (EAL passes both); 0 and 0 mean
        plain vectors compared by masked cosine."""
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")
        if min_samples < 1:
            raise ValueError(f"min_samples must be at least 1, got {min_samples}")
        if situational < 0:
            raise ValueError(f"situational width must be non-negative, got {situational}")
        self._eps = eps
        self._min_samples = min_samples
        if reaction < 0 or (reaction and not situational):
            raise ValueError("a reaction block is only defined on ESVC vectors (situational > 0)")
        self._distance = (
            (lambda a, b: block_cosine_distance(a, b, situational, reaction)) if situational
            else cosine_distance
        )
        self._vectors: list[np.ndarray] = []
        self._pads: list[PADCoordinate] = []
        self._sample_weights: list[float] = []
        self._item_ids: list[int] = []
        self._clusters: list[Cluster] = []
        self._pending: list[int] = []
        self._refit_count = 0
        self._next_identifier = 0
        self._revision = 0

    @property
    def eps(self) -> float:
        return self._eps

    @property
    def min_samples(self) -> int:
        return self._min_samples

    @property
    def clusters(self) -> tuple[Cluster, ...]:
        return tuple(self._clusters)

    @property
    def pending(self) -> tuple[int, ...]:
        """Points fitting no existing cluster. Reaching `min_samples` forces a refit."""
        return tuple(self._pending)

    @property
    def refit_count(self) -> int:
        return self._refit_count

    @property
    def revision(self) -> int:
        """Increments whenever the cluster set changes.

        Lets dependents (the Access Tree) rebuild only when there is something
        new to rebuild from, rather than on every write.
        """
        return self._revision

    def __len__(self) -> int:
        return len(self._vectors)

    # ── Adding points ───────────────────────────────────────────────────────

    def add(
        self,
        vector: np.ndarray,
        pad: PADCoordinate,
        item_id: int,
        sample_weight: float = 1.0,
    ) -> int:
        """Add one point, assigning it incrementally and refitting if warranted.

        `item_id` is the durable substrate identity this point came from. The
        cluster it lands in is a derived view and will be renumbered by the next
        refit; the item id is what credit assignment keys to (§11).
        """
        if sample_weight < 0.0:
            raise ValueError(f"sample_weight must be non-negative, got {sample_weight}")

        index = len(self._vectors)
        self._vectors.append(np.asarray(vector, dtype=float))
        self._pads.append(pad)
        self._sample_weights.append(float(sample_weight))
        self._item_ids.append(int(item_id))

        cluster = self._incremental_assign(index)
        if cluster is None:
            self._pending.append(index)
            if len(self._pending) >= self._min_samples:
                self.refit()
        return index

    def _incremental_assign(self, index: int) -> Cluster | None:
        vector = self._vectors[index]
        best: Cluster | None = None
        best_distance = math.inf
        for cluster in self._clusters:
            for core in cluster.core_indices:
                distance = self._distance(vector, self._vectors[core])
                if distance <= self._eps and distance < best_distance:
                    best, best_distance = cluster, distance
        if best is not None:
            best.member_indices.add(index)
            self._recompute(best)
            self._revision += 1
        return best

    # ── Refitting ───────────────────────────────────────────────────────────

    def refit(self) -> None:
        """Run DBSCAN over every point, carrying pattern weight forward."""
        if not self._vectors:
            return

        fitted = DBSCAN(
            eps=self._eps,
            min_samples=self._min_samples,
            metric="precomputed",
        ).fit(pairwise_distances(self._vectors, self._distance),
              sample_weight=np.array(self._sample_weights))
        labels = fitted.labels_

        rebuilt: list[Cluster] = []
        for label in sorted(set(labels) - {-1}):
            members = {int(i) for i in np.flatnonzero(labels == label)}
            cluster = Cluster(
                identifier=self._next_identifier,
                member_indices=members,
            )
            self._next_identifier += 1
            rebuilt.append(cluster)

        # DBSCAN reports core points globally; attribute each to its cluster.
        core = {int(i) for i in fitted.core_sample_indices_}
        for cluster in rebuilt:
            cluster.core_indices = cluster.member_indices & core
            self._recompute(cluster)

        self._clusters = rebuilt
        self._pending = [int(i) for i in np.flatnonzero(labels == -1)]
        self._refit_count += 1
        self._revision += 1

    def _recompute(self, cluster: Cluster) -> None:
        indices = sorted(cluster.member_indices)
        if not indices:
            cluster.centroid = None
            cluster.emotion = None
            return
        weights = np.array([self._sample_weights[i] for i in indices])
        vectors = np.vstack([self._vectors[i] for i in indices])
        # Per component over the members that have it (see `masked_weighted_mean`); falls
        # back to an unweighted mean only where every weight is zero, where a weighted mean
        # is undefined rather than merely small.
        cluster.centroid = masked_weighted_mean(vectors, weights)
        cluster.emotion = pad_module.weighted_mean(
            [self._pads[i] for i in indices], weights
        )

    # ── Queries ─────────────────────────────────────────────────────────────

    def nearest(self, vector: np.ndarray) -> tuple[Cluster | None, float]:
        """Nearest cluster by centroid, and its cosine distance.

        Returns infinity with no clusters — the minimum over an empty set. That
        is what makes match confidence evaluate to zero at n=0 by limit rather
        than by a special case.
        """
        best: Cluster | None = None
        best_distance = math.inf
        for cluster in self._clusters:
            if cluster.centroid is None:
                continue
            distance = self._distance(vector, cluster.centroid)
            if distance < best_distance:
                best, best_distance = cluster, distance
        return best, best_distance

    def points(self):
        """Every stored point as (item id, vector, emotion, view weight) — what R5's blend reads.

        Replaces `nearest_items`, whose count (`EAL_NEAREST_ITEMS`, a CALIBRATE constant)
        decided how many memories could share a turn's credit. The blend weights every memory
        by similarity instead, so there is no count to choose.
        """
        return zip(self._item_ids, self._vectors, self._pads, self._sample_weights)

    def distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """This space's distance: ESVC block-aware when built with a situational width."""
        return self._distance(a, b)

    def contributions(self, cluster: Cluster) -> tuple[tuple[int, float], ...]:
        """How much each member item accounts for this cluster, as (item id, share).

        Share is proximity to the centroid times the member's view weight,
        normalised to sum to 1. Proximity reuses `exp(-d / eps)` — the same
        falloff match confidence uses, so "close to this pattern" means one
        thing throughout rather than two.

        Keyed to item ids rather than to the cluster, because clusters are a
        derived view that the next refit will renumber, while items are durable.
        Returns empty for a cluster with no centroid or no surviving weight,
        which distributes nothing rather than distributing arbitrarily.
        """
        if cluster.centroid is None:
            return ()

        shares: list[tuple[int, float]] = []
        for index in sorted(cluster.member_indices):
            proximity = math.exp(
                -self._distance(self._vectors[index], cluster.centroid) / self._eps
            )
            shares.append(
                (self._item_ids[index], proximity * self._sample_weights[index])
            )

        total = sum(share for _, share in shares)
        if total == 0.0:
            return ()
        return tuple((item_id, share / total) for item_id, share in shares)
