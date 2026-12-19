"""Reward — credit assignment and prediction-error self-reward (§11)."""

from nyrel.reward.credit import PendingDecision, RewardLedger, prediction_error
from nyrel.reward.cycle import SelfRewardCycle, TurnReward
from nyrel.reward import persistence
from nyrel.reward.plasticity import EmotionalConsolidation
from nyrel.reward.prediction import Prediction, SuccessorMemory

__all__ = [
    "EmotionalConsolidation",
    "PendingDecision",
    "Prediction",
    "RewardLedger",
    "SelfRewardCycle",
    "SuccessorMemory",
    "TurnReward",
    "persistence",
    "prediction_error",
]
