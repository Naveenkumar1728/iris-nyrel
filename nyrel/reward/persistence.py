"""Persisting earned state (§11, §13, §18).

**What is here cannot be reconstructed at any price.** Reward standing,
successor estimates, measured error norms and the consolidation accumulator are
*earned* — they are what the instance learned, not a view over what it stored.
Losing them on exit would void the project's longitudinal claims outright: path
dependence, personality compounding turn over turn, the realization gap
shrinking, and early interactions weighing more than late ones are every one of
them measured across sessions. An instance that forgets at shutdown cannot
demonstrate any of it however correct the arithmetic is.

**`ClusterSpace` is deliberately not persisted.** It is derivable by re-ingesting
the substrate, and re-deriving it each start is what keeps clusters honestly a
view over the substrate rather than quietly becoming a store — the standing rule
in CLAUDE.md.

**The accumulator persists as the accumulator.** Saving the bounded readout and
reloading it as the accumulator would apply the saturating map one extra time
per restart, which is §11's compounding flattening bug reintroduced through the
save path. Across many sessions it would look like slow personality flattening
rather than like a defect. `test_reward_persistence.py` holds a save→load→save
identity test and a many-restart no-drift test for exactly that reason.
"""

from __future__ import annotations

import json
from pathlib import Path

from nyrel import config
from nyrel.reward.cycle import SelfRewardCycle
from nyrel.reward.plasticity import EmotionalConsolidation

FORMAT_VERSION = 1


def to_dict(
    cycle: SelfRewardCycle, consolidation: EmotionalConsolidation
) -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "cycle": cycle.state_dict(),
        "consolidation": consolidation.state_dict(),
    }


def from_dict(payload: dict) -> tuple[SelfRewardCycle, EmotionalConsolidation]:
    version = payload.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(
            f"unsupported reward format version {version!r}, expected {FORMAT_VERSION}"
        )
    return (
        SelfRewardCycle.from_state(payload["cycle"]),
        EmotionalConsolidation.from_state(payload["consolidation"]),
    )


def save(
    cycle: SelfRewardCycle,
    consolidation: EmotionalConsolidation,
    path: Path = config.REWARD_STATE_PATH,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(to_dict(cycle, consolidation), indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def load(
    path: Path = config.REWARD_STATE_PATH,
) -> tuple[SelfRewardCycle, EmotionalConsolidation]:
    """Load earned state, or start fresh if there is none.

    A missing file is first boot, not an error — the same reading the substrate
    takes.
    """
    if not path.exists():
        return SelfRewardCycle(), EmotionalConsolidation()
    return from_dict(json.loads(path.read_text(encoding="utf-8")))
