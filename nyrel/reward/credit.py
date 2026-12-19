"""Credit assignment for the one-turn-late self-reward (§11).

**Credit is keyed to memory items, never to clusters.** Clusters are a derived
view over the substrate — the next refit renumbers them, may split one into two
or merge two into one, and DBSCAN's labels are not stable across runs. Any
durable state keyed to a cluster identifier would need a tie-break rule for
splits and merges that the math does not determine, and inventing one would be
authoring. Items are durable and already carry stable ids, so credit attaches
there and the ambiguity never arises.

This is why the mechanism needs no special cases:

* a **split** distributes credit across both successors in proportion to where
  the members landed, because the members are what carried the credit;
* a **merge** lands it in one place for the same reason;
* a cluster **dissolving into noise** still updates its former members;
* **reason-from-scratch** is the degenerate case — no match, so the turn's
  credit goes wholly to the single item that turn newly wrote.

The next refit re-derives centroids from the updated items, so what was learned
propagates into the pattern structure without ever having been stored on it.
"""

from __future__ import annotations

from dataclasses import dataclass

from nyrel import config
from nyrel.emotion.pad import PADCoordinate
from nyrel.qc.delta import RunningScale


@dataclass(frozen=True, slots=True)
class PendingDecision:
    """A decision awaiting the outcome that will score it, one turn later.

    §11's anti-circularity argument depends on this gap: a reward computed at
    the same instant from the same inputs as the decision can only confirm it.
    The outcome did not exist when the decision was made, so it carries genuinely
    new information.
    """

    predicted: PADCoordinate
    """The coordinate this decision expected the next turn to land on."""

    contributions: tuple[tuple[int, float], ...]
    """(item id, share) pairs, shares summing to 1 — who gets the credit."""


def prediction_error(predicted: PADCoordinate, actual: PADCoordinate) -> float:
    """Euclidean distance in PAD space (§11, §8's metric rule).

    Euclidean rather than cosine because a prediction that got the emotion's
    direction right but its intensity badly wrong is a bad prediction, and
    cosine would score it as perfect.
    """
    return predicted.distance_to(actual)


class RewardLedger:
    """Accumulated reward per memory item.

    Deliberately not a field on `MemoryItem`: items are frozen and append-only
    (§6 requires that nothing written is later altered or discarded), so what an
    item has since earned lives beside it rather than inside it.
    """

    def __init__(self) -> None:
        self._totals: dict[int, float] = {}
        self._balance_scale = RunningScale(1, config.REWARD_SCALE_EMA_ALPHA)

    def __len__(self) -> int:
        return len(self._totals)

    def total_for(self, item_id: int) -> float:
        """Accumulated reward for one item. Zero for an item never credited."""
        return self._totals.get(item_id, 0.0)

    @property
    def totals(self) -> dict[int, float]:
        return dict(self._totals)

    @property
    def balance_scale(self) -> float:
        """Measured typical magnitude of an item's accumulated balance.

        The unit §8's trust radius expresses standing in, so "well credited"
        means well credited *for this instance* rather than against an absolute
        number. Updated when balances change, never at match time — matching
        must not mutate what it reads.
        """
        return float(self._balance_scale.current[0])

    def state_dict(self) -> dict:
        return {
            "totals": {str(k): v for k, v in self._totals.items()},
            "balance_scale": self._balance_scale.state_dict(),
        }

    @classmethod
    def from_state(cls, state: dict) -> "RewardLedger":
        ledger = cls()
        ledger._totals = {int(k): float(v) for k, v in state["totals"].items()}
        ledger._balance_scale = RunningScale.from_state(state["balance_scale"])
        return ledger

    def distribute(
        self, contributions: tuple[tuple[int, float], ...], reward: float
    ) -> None:
        """Split `reward` across contributors in proportion to their shares.

        Shares are expected to sum to 1; they are renormalised defensively so a
        caller passing a partial set cannot silently inflate or deflate the
        total handed out.
        """
        total_share = sum(share for _, share in contributions)
        if total_share == 0.0:
            return
        for item_id, share in contributions:
            updated = self._totals.get(item_id, 0.0) + reward * (share / total_share)
            self._totals[item_id] = updated
            self._balance_scale.observe([abs(updated)])
