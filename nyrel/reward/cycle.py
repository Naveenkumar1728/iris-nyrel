"""The one-turn-late self-reward cycle (§11).

A decision is recorded with what it expects to happen next; the following turn's
actual coordinate settles it. §11's anti-circularity argument lives in that gap —
a reward computed at the same instant from the same inputs could only confirm
the decision, never correct it.

**The target is the instance's own coordinate, never an inferred external
state.** Both readings survive the anti-circularity argument, so that could not
decide it; what decides it is Micro-AI #3, which has no user. An
inferred-user-state target would leave #3's reward undefined throughout
idle/self-growth — the exact window §13's substrate monitoring exists to cover —
and would need a second bespoke mechanism for it. Own-coordinate works
identically for #2 and #3, active and idle. The world-model property survives
intact: the user's next input is the dominant driver of the AI's next
coordinate, so predicting your own next state accurately entails having modelled
the user well.

**Scoring is relative to the instance's own norm.** Reward is
`exp(-error / scale)` where `scale` is a measured running mean of this
instance's own prediction errors — so it asks "was that better than I usually
do", not "was that close in absolute terms". Structurally the same
relative-baseline pattern as §10's convergence threshold, a third application of
the same idea.

**The update signal is signed, and had to be made so.** `exp(-error/scale)` is
strictly positive, so feeding it to the ledger directly meant every turn
reinforced and standing could only ever grow — a poorly-performing pattern would
never be unlearned. Measured before this was built: over eight decisions
including four deliberately unrelated queries, pattern weight rose on every
single one, a near-worthless 0.001 reward still moved a total upward, and
nothing decreased. Centering the reward on its own running mean makes it a
genuine prediction error: better than typical is positive, worse is negative,
and the zero point is measured rather than authored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import math

from nyrel import config
from nyrel.eal.instance import AppliedEmotion
from nyrel.emotion.pad import PADCoordinate
from nyrel.qc.delta import RunningScale
from nyrel.reward.credit import PendingDecision, RewardLedger, prediction_error
from nyrel.reward.prediction import SuccessorMemory


@dataclass(frozen=True, slots=True)
class TurnReward:
    error: float
    reward: float
    """`exp(-error / scale)`, strictly positive — accuracy relative to this
    instance's own typical error."""

    signal: float
    """`reward` centred on its own running mean. Signed: this is what the ledger
    accumulates, so standing can fall as well as rise."""

    contributions: tuple[tuple[int, float], ...]
    learned_weight: float


class SelfRewardCycle:
    """Holds one pending decision and settles it against the next turn."""

    def __init__(self, alpha: float = config.REWARD_SCALE_EMA_ALPHA) -> None:
        self._ledger = RewardLedger()
        self._successors = SuccessorMemory()
        self._error_scale = RunningScale(1, alpha)
        self._reward_mean = RunningScale(1, alpha)
        self._error_scale_anchor: float | None = None
        self._pending: PendingDecision | None = None

    @property
    def predictability(self) -> float:
        """Error-scale contraction: how much less surprising the world has become.

        The instance's own prediction-error scale at a frozen early point in its
        life, over its value now. Above 1 means error has shrunk since the
        anchor — the instance predicts itself better than it used to. It is what
        §13's ceiling reads (§18.54).

        **This is a substitute for §13's reward ceiling, not an implementation
        of it.** §11 normalises reward twice — by the error scale, then by
        centring on its own running mean — so a *sustained* level cannot
        register at all; measured, `exp(-error / EMA(|error|))` converges to
        exp(-1) regardless of how strongly the instance is being reinforced
        (§18.49). No quantity derived from reward can express what §13 asked
        for. This measures **predictability, not reinforcement**, which is a
        narrower claim with the virtue of being true.

        **The frozen anchor is why it escapes the normalisation**, and it is the
        same structural move as §18.26's raw/raw convergence fix: a reference
        that cannot be moved by the thing it measures. Both failures had the
        same shape — a yardstick that adapts to what it is measuring reports
        nothing — and both fixes freeze the reference.

        Returns 1.0 — no contraction — until the anchor is set. **That is the
        mechanism's weakest point and it is where §17 says it matters most**:
        a fresh instance has the least history to anchor against, and §17 says
        the ceiling matters most for fresh instances.
        """
        if self._error_scale_anchor is None:
            return 1.0
        current = float(self._error_scale.current[0])
        return self._error_scale_anchor / (current + config.REWARD_SCALE_EPSILON)

    @property
    def ledger(self) -> RewardLedger:
        return self._ledger

    @property
    def successors(self) -> SuccessorMemory:
        return self._successors

    @property
    def pending(self) -> PendingDecision | None:
        return self._pending

    def record_decision(
        self, applied: AppliedEmotion, new_item_id: int | None = None
    ) -> PendingDecision:
        """Record a decision and what it expects to follow.

        `new_item_id` covers reason-from-scratch: with no pattern matched there
        are no contributors, so the turn's credit and its successor evidence
        both attach to the single item the turn newly wrote.
        """
        # Blended, not switched. The previous rule credited *only* the newly
        # written item whenever no cluster matched, which is a hard boundary
        # drawn from a continuous signal — and it made §11's learned successor
        # structurally inert, since a fresh item is never matched again and its
        # evidence therefore never accumulates. Measured: learned_weight was
        # 0.000 on every turn, so the prediction was pure persistence throughout,
        # which is the scored inertia §11 exists to avoid. See §18.32.
        # **At most one decision outstanding, and every recorded decision is
        # either settled or explicitly discarded.** Held until now only by
        # `take_turn`'s ordering — it settles before it records — and by
        # §18.48's discard at the silence transition. Nothing said so.
        #
        # §16's Direction B breaks it: a user interruption produces a second
        # decision from one utterance. Overwriting silently would drop the first
        # decision's settlement entirely — no prediction error, no ledger
        # update, no successor evidence — and a missing settlement is invisible
        # by construction, because nothing downstream is waiting for it.
        #
        # Loud rather than silent, before the path that breaks it exists.
        if self._pending is not None:
            raise RuntimeError(
                "a decision is already outstanding; settle it or discard it "
                "before recording another. Overwriting would drop its "
                "settlement, and a dropped settlement leaves no trace (§18.52)"
            )

        share = applied.novelty_share
        contributions = tuple(
            (item_id, weight * (1.0 - share))
            for item_id, weight in applied.contributions
        )
        if new_item_id is not None:
            contributions += ((new_item_id, share),)

        prediction = self._successors.predict(contributions, persistence=applied.pad)
        self._pending = PendingDecision(
            predicted=prediction.coordinate, contributions=contributions
        )
        return self._pending

    def state_dict(self) -> dict:
        """Everything this cycle has earned. None of it is reconstructible."""
        return {
            "ledger": self._ledger.state_dict(),
            "successors": self._successors.state_dict(),
            "error_scale": self._error_scale.state_dict(),
            "reward_mean": self._reward_mean.state_dict(),
            "error_scale_anchor": self._error_scale_anchor,
            "pending": (
                None
                if self._pending is None
                else {
                    "predicted": list(self._pending.predicted.to_array()),
                    "contributions": [
                        [item_id, share]
                        for item_id, share in self._pending.contributions
                    ],
                }
            ),
        }

    @classmethod
    def from_state(cls, state: dict) -> "SelfRewardCycle":
        cycle = cls()
        cycle._ledger = RewardLedger.from_state(state["ledger"])
        cycle._successors = SuccessorMemory.from_state(state["successors"])
        cycle._error_scale = RunningScale.from_state(state["error_scale"])
        cycle._reward_mean = RunningScale.from_state(state["reward_mean"])
        cycle._error_scale_anchor = state.get("error_scale_anchor")

        pending = state["pending"]
        cycle._pending = (
            None
            if pending is None
            else PendingDecision(
                predicted=PADCoordinate.from_array(pending["predicted"]),
                contributions=tuple(
                    (int(item_id), float(share))
                    for item_id, share in pending["contributions"]
                ),
            )
        )
        return cycle

    def credited(
        self,
        contributions: tuple[tuple[int, float], ...],
        item_emotions: Mapping[int, PADCoordinate],
    ) -> list[tuple[float, PADCoordinate]]:
        """(accumulated balance, that item's emotion) pairs for consolidation.

        The balance rather than the turn's share, so what moves the emotional
        pattern is an item's standing across its whole history — see
        `plasticity.EmotionalConsolidation`.
        """
        return [
            (self._ledger.total_for(item_id), item_emotions[item_id])
            for item_id, _ in contributions
            if item_id in item_emotions
        ]

    def discard_pending(self) -> None:
        """Drop an outstanding decision without scoring it.

        For a turn that failed part-way: it has no outcome, so there is nothing
        for its prediction to have been right or wrong about. Left in place, it
        would be settled against the *next* turn's coordinate instead, silently
        turning §11's one-turn-late into two-turns-late and scoring a prediction
        against an outcome it was never about.
        """
        self._pending = None

    def settle(self, actual: PADCoordinate) -> TurnReward | None:
        """Score the pending decision against what actually happened.

        `actual` is the instance's own coordinate — main PAD for Micro-AI #2,
        self-referential PAD for Micro-AI #3. Returns None when nothing is
        pending, which is the first turn of a conversation rather than an error.
        """
        pending = self._pending
        if pending is None:
            return None

        error = prediction_error(pending.predicted, actual)

        scale = float(self._error_scale.observe([error])[0])
        reward = math.exp(-error / (scale + config.REWARD_SCALE_EPSILON))

        # Freeze the contraction anchor once the scale has enough observations
        # to mean something. Frozen rather than trailing: a reference that moves
        # with what it measures is exactly what §18.49 found unable to report
        # anything, and §18.26 is the same lesson on the convergence side.
        if (self._error_scale_anchor is None
                and self._error_scale.count >= config.PREDICTABILITY_ANCHOR_SETTLEMENTS):
            self._error_scale_anchor = scale

        mean = float(self._reward_mean.observe([reward])[0])
        # First settlement: the mean equals the reward, so the signal is exactly
        # zero. With no history nothing is better or worse than typical, which
        # is the right limit rather than a special case.
        signal = reward - mean

        learned_weight = self._successors.predict(
            pending.contributions, persistence=pending.predicted
        ).learned_weight

        self._ledger.distribute(pending.contributions, signal)
        self._successors.update(pending.contributions, actual)
        self._pending = None

        return TurnReward(
            error=error,
            reward=reward,
            signal=signal,
            contributions=pending.contributions,
            learned_weight=learned_weight,
        )
