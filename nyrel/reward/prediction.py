"""Learned per-pattern successor estimates (§11).

**What the AI expects to happen next, learned rather than assumed.** §11's
expectation has to be capable of being *informatively wrong* — a prediction that
merely restates the decision can only score inertia. Predicting the applied
emotion, or the matched cluster's emotion, both do exactly that, since the
applied emotion is already a blend of the cluster's. So the expectation is
learned: each memory item accumulates the coordinate that actually followed when
it was part of a matched pattern.

**Keyed to items, never to clusters**, per the standing rule in CLAUDE.md, and
updated through the same contribution-weighted distribution the reward ledger
uses. A split, a merge, or a cluster dissolving needs no special handling,
because what carries the estimate is the members.

**Cold start is a limit, not a branch.** The prediction is

    w · learned_successor + (1 - w) · persistence

where persistence is the post-decision coordinate — the standard naive forecast,
authoring no value — and `w = W / (1 + W)` saturates in the accumulated evidence
weight `W`. At zero evidence `w` is exactly 0 and the learned term drops out
entirely, so the arbitrary starting coordinate never leaks into the result. Same
structural shape as EAL's confidence blend, and the same reasoning that closed
§18.11.
"""

from __future__ import annotations

from dataclasses import dataclass

from nyrel import config
from nyrel.emotion import pad as pad_module
from nyrel.emotion.pad import NEUTRAL, PADCoordinate


@dataclass(frozen=True, slots=True)
class Prediction:
    coordinate: PADCoordinate
    evidence: float
    """Accumulated successor evidence behind this prediction."""

    learned_weight: float
    """How much of the prediction came from learning rather than persistence.
    Zero at cold start, approaching 1 as evidence accumulates."""


class SuccessorMemory:
    """Per-item running estimate of the coordinate that followed."""

    def __init__(self) -> None:
        self._coordinates: dict[int, PADCoordinate] = {}
        self._evidence: dict[int, float] = {}

    def __len__(self) -> int:
        return len(self._evidence)

    def evidence_for(self, item_id: int) -> float:
        return self._evidence.get(item_id, 0.0)

    def successor_for(self, item_id: int) -> PADCoordinate:
        """The learned successor, or NEUTRAL where nothing has been learned.

        NEUTRAL here is never used as a value — at zero evidence the prediction
        blend weights it to exactly zero. It is a placeholder that cannot leak.
        """
        return self._coordinates.get(item_id, NEUTRAL)

    def predict(
        self,
        contributions: tuple[tuple[int, float], ...],
        persistence: PADCoordinate,
    ) -> Prediction:
        """Contribution-weighted prediction of the next coordinate."""
        weights = [
            share * self.evidence_for(item_id) for item_id, share in contributions
        ]
        total = sum(weights)

        learned = pad_module.weighted_mean(
            [self.successor_for(item_id) for item_id, _ in contributions], weights
        )
        # Saturating in evidence: 0 at none, approaching 1 as it accumulates.
        # At total == 0 this is exactly 0, so `learned` (NEUTRAL) contributes
        # nothing and the prediction is pure persistence — no branch required.
        learned_weight = total / (1.0 + total)

        return Prediction(
            coordinate=persistence.blend(learned, learned_weight),
            evidence=total,
            learned_weight=learned_weight,
        )

    def state_dict(self) -> dict:
        return {
            "coordinates": {
                str(item_id): list(coordinate.to_array())
                for item_id, coordinate in self._coordinates.items()
            },
            "evidence": {
                str(item_id): value for item_id, value in self._evidence.items()
            },
        }

    @classmethod
    def from_state(cls, state: dict) -> "SuccessorMemory":
        memory = cls()
        memory._coordinates = {
            int(item_id): PADCoordinate.from_array(values)
            for item_id, values in state["coordinates"].items()
        }
        memory._evidence = {
            int(item_id): float(value) for item_id, value in state["evidence"].items()
        }
        return memory

    def update(
        self, contributions: tuple[tuple[int, float], ...], actual: PADCoordinate
    ) -> None:
        """Fold the observed outcome into each contributor's running estimate.

        A weighted running mean, so there is no learning rate to pick. The first
        observation for an item moves its estimate all the way to `actual`,
        which is the correct limit — one observation is the whole of what is
        known — and later ones move it less as evidence accumulates.
        """
        for item_id, share in contributions:
            evidence = self._evidence.get(item_id, 0.0) + share
            step = share / (evidence + config.REWARD_SCALE_EPSILON)
            self._coordinates[item_id] = self.successor_for(item_id).blend(actual, step)
            self._evidence[item_id] = evidence
