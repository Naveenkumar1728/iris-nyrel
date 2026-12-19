"""Pattern match confidence and the novelty emotion (§8).

**No hard known/novel boundary.** Confidence is `exp(-d / eps)`, a continuous
function of distance to the nearest cluster, and the applied emotion is a blend
weighted by it. Nothing crosses a line between "recognised" and "new" — a
half-familiar situation produces a half-novel emotion, which is the point.

`eps` doubles as the distance scale rather than a second constant being
introduced: it is already DBSCAN's notion of how far apart two situations can be
and still count as the same one, so it is the natural unit for how quickly
confidence should fall off.

**Zero clusters resolves as a limit.** The nearest-cluster distance is the
minimum over an empty set, which is infinity, so confidence is `exp(-inf)` =
0.0 by evaluation. There is no `if n == 0` anywhere, and the blend goes fully to
novelty precisely when there is nothing to match against.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from nyrel import config
from nyrel.eal.clustering import Cluster, ClusterSpace
from nyrel.emotion.pad import PADCoordinate


@dataclass(frozen=True)
class Match:
    cluster: Cluster | None
    distance: float
    confidence: float
    """Continuous in [0, 1). Reaches 1.0 only at distance zero, and approaches
    but never reaches 0 at any finite distance."""

    trust: float = 1.0
    """Effective-radius multiplier from the matched members' standing. Exactly
    1.0 when nothing has been credited yet."""


def trust_multiplier(
    contributions: tuple[tuple[int, float], ...],
    balances: Mapping[int, float],
    balance_scale: float,
) -> float:
    """How far a pattern's match radius stretches or shrinks with its standing.

    `r = exp(tanh(mean signed credit / scale))`, bounded to `[1/e, e]` because
    `tanh` is. Density and trust are two different questions that share the word
    "weight": how much material is here is DBSCAN's `sample_weight` and
    legitimately grows monotonically, while how much to rely on it is the signed
    ledger. Letting monotone frequency feed confidence would reintroduce the
    unearned-standing defect removed from the reward path — the same bug through
    a different door.

    Read per item at match time, so no state is keyed to a cluster and the
    standing rule holds. At zero credit the mean is 0, `tanh(0)` is 0, and `r` is
    exactly 1 — identical behaviour to having no trust model at all, reached as
    a limit rather than through a branch.
    """
    total_share = sum(share for _, share in contributions)
    if total_share == 0.0:
        return 1.0
    mean_credit = (
        sum(balances.get(item_id, 0.0) * share for item_id, share in contributions)
        / total_share
    )
    return math.exp(
        math.tanh(mean_credit / (balance_scale + config.REWARD_SCALE_EPSILON))
    )


@dataclass(frozen=True)
class Blend:
    """R5: what her memory says about a situation, as a similarity-weighted blend."""

    emotion: PADCoordinate | None
    """The similarity-weighted mean of remembered emotions; None when nothing is stored."""

    confidence: float
    """Familiarity: the falloff `exp(-d / (eps·trust))` of the MOST similar memory. It is the
    most similar one rather than a mean, because "have I met this before" is answered by the
    closest memory, not diluted by every unrelated one."""

    contributions: tuple[tuple[int, float], ...]
    """(item id, share) over every memory with weight, shares summing to 1 — what §11's reward
    distributes across. Keyed to durable item ids."""

    nearest_distance: float
    """Distance to the most similar memory; infinity with nothing stored."""


def blend(
    space: ClusterSpace,
    vector: np.ndarray,
    balances: Mapping[int, float] | None = None,
    balance_scale: float = 0.0,
) -> Blend:
    """Similar memories blend, weighted by similarity (R5) — a gradient, not the top-1 cluster.

    Each memory i contributes `wᵢ = exp(-dᵢ / (eps·trustᵢ)) · viewᵢ`: its similarity to the
    situation through the falloff EAL already used for proximity (so "similar" means one thing
    throughout), times this instance's view weight for it. Its standing scales its own radius
    through `trust_multiplier`, read per item, as the trust radius always was. A situation
    between two remembered ones therefore gets an emotion between theirs.

    Clusters are not consulted: the blend is over items, so it works from the first memory,
    before `min_samples` recurrences exist — the gap §18.32 recorded for credit, closed for the
    emotion too. With nothing stored every quantity takes its limit: no emotion, confidence
    exp(-inf) = 0, no contributions.
    """
    weights, pads, ids, nearest = [], [], [], math.inf
    best = 0.0
    for item_id, stored, pad, view in space.points():
        distance = space.distance(vector, stored)
        trust = (trust_multiplier(((item_id, 1.0),), balances, balance_scale)
                 if balances is not None else 1.0)
        k = math.exp(-distance / (space.eps * trust))
        nearest = min(nearest, distance)
        best = max(best, k)
        weights.append(k * view)
        pads.append(pad)
        ids.append(item_id)
    total = sum(weights)
    if total == 0.0:
        return Blend(emotion=None, confidence=best, contributions=(), nearest_distance=nearest)
    from nyrel.emotion import pad as pad_module
    return Blend(
        emotion=pad_module.weighted_mean(pads, weights),
        confidence=best,
        contributions=tuple((i, w / total) for i, w in zip(ids, weights) if w > 0.0),
        nearest_distance=nearest,
    )


def match(
    space: ClusterSpace,
    vector: np.ndarray,
    balances: Mapping[int, float] | None = None,
    balance_scale: float = 0.0,
) -> Match:
    """Find the nearest pattern and how confident the match is.

    With `balances` supplied, the matched pattern's standing stretches or shrinks
    its effective radius (see `trust_multiplier`). Without it the multiplier is
    1.0 and confidence is distance-only.
    """
    cluster, distance = space.nearest(vector)

    trust = 1.0
    if cluster is not None and balances is not None:
        trust = trust_multiplier(
            space.contributions(cluster), balances, balance_scale
        )

    return Match(
        cluster=cluster,
        distance=distance,
        confidence=math.exp(-distance / (space.eps * trust)),
        trust=trust,
    )


def novelty_emotion(
    current: PADCoordinate,
    confidence: float,
    gain: float = config.EAL_NOVELTY_AROUSAL_GAIN,
) -> PADCoordinate:
    """The emotion unfamiliarity itself produces (§8, §15).

    **Arousal only.** Unfamiliarity raising arousal is the orienting response —
    pre-cognitive, reflexive, and RER-shaped in exactly the way §15's own
    example ("very high amplitude → mild arousal spike") is. That makes it
    legitimate seed content rather than authored personality.

    **Pleasure and dominance are deliberately untouched**, carried through from
    `current`. Specifying them would be authoring what the AI finds pleasant or
    feels in control of, which is precisely the personality-defining content §15
    forbids.

    Since Q1 (2026-10-01) `current` is the LEVEL the unfamiliar share starts from:
    her read reaction to the situation when there is one, her current emotion when
    there is not (`EALInstance.decide`). Either way this function only adds the
    reflex to it; it supplies no pleasure and no dominance of its own.

    The increase scales with `1 - confidence`, so a well-matched situation
    produces almost none — which is habituation falling out of the same
    expression rather than being added to it.
    """
    return PADCoordinate(
        pleasure=current.pleasure,
        arousal=current.arousal + gain * (1.0 - confidence),
        dominance=current.dominance,
    )
