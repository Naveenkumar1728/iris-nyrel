"""The 7DS safety layer (§13), as the lead ruled it on 2026-10-19 (D-7DS).

**Bias inputs, never force outputs.** Everything here changes what gets *retrieved* for her to
reason about. Nothing writes an emotional coordinate, blocks an output, or overrides a decision —
which is why genuine non-convergence remains possible.

**It watches the WHOLE memory-emotion substrate, ALL the time** — in conversation, in idle
thinking, in genesis and in silence — on LIVE values. Five channels, every emotion quantity she
has, none exempt:

* ``main`` — her main emotion;
* ``thought`` — her thought-side (self-referential) emotion;
* ``consolidation`` — the consolidated pattern's readout (never the private accumulator);
* ``applied`` — the emotion decided at each step, a turn's or a thought's;
* ``memory`` — the emotions stored on her memories, in the order they were written.

**A channel is read as the series of its UPDATES, never sampled while it stands still.** Before
this, 7DS read the main emotion at every logged step; in idle nothing moves the main emotion, so
its window filled with one repeated value — a frozen reading — which first read as total
"collapse" (full strength on an artefact) and then as no drift at all, while her thought-side
emotion drifted in a straight line unseen (the audit of 2026-10-18). Now a channel that is not
moving adds no points, and a channel that is moving is always in view — before her first
conversation too, when only her thoughts move.

**Every signal is judged against what HEALTHY life produced — measured, never chosen.** Measured
first, as the lead ordered: on the current pipeline, §13's raw Layer 1 read about 0.95 in
ordinary operation, nearly all of it on the consolidation channel — consolidation integrates her
experience, so healthy learning moves it one way for many steps, which raw persistence cannot tell
from pathology. So each signal, per channel and per mode, acts only by how far it goes BEYOND the
largest value healthy runs produced for that channel in that mode (`config.SEVENDS_*_CEILINGS`,
from `artifacts/memory_2026_10/s7ds_measure.py`), scaled continuously: just beyond healthy is a
mild bias, far beyond it a strong one. A pair with no measured value applies no pressure, and the
reading says so.

**Layer 1 (proactive)** — per channel, directional persistence and breadth change over its
window, the formalisation §13 already had, beyond its healthy maximum. Persistence is now read against what WANDERING would
give for as many steps: a path of n random steps has net displacement about 1/√n of its length
(exactly, for Gaussian steps), so only persistence beyond that is evidence. Without this, the
first two or three updates of any channel read as a perfectly straight line — full strength on
no evidence. Derived, not chosen; one step is no evidence at all.

**Layer 2 (reactive)** — the same response, harder, on any of:

* a CEILING BREACH: a channel's latest SWING (how much it fluctuates) or its INTENSITY (how far
  from neutral it is — §13: "the ceilings themselves are intensity ceilings") beyond the largest
  measured for that channel in that mode on the current pipeline (re-derived from measurement as
  the lead ordered; they replace the predictability ceiling of 10, which was calibrated on the old
  pipeline and could not see idle at all);
* a SINGLE EMOTION REPEATEDLY REINFORCED: one PAD axis of one channel pushed the same way step
  after step — per-axis persistence beyond wandering — further than the largest such push
  measured for that channel in that mode (`config.SEVENDS_REINFORCEMENT_CEILINGS`). This is what
  names *which* emotion (an axis and a sign; the label is annotation only), which §13 kept
  Layer 2 for. Judged against measurement, not against wandering alone, because two channels are
  smoothed by construction — consolidation integrates experience and the main emotion takes its
  readout — so ordinary learning moves them one way for many steps (a stub conversation read
  1.0 on them against the random-walk yardstick alone).

Per channel the three combine as a soft OR, so Layer 2 only ever scales the response up; across
channels the strongest one sets the strength, and the direction to pull against is the
strength-weighted sum of the channels' directions. No mode switch, no trigger point.

**Counterbalancing biases along two existing gradients**, as before: away from the drift
direction, and toward lower self-referentiality weight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from nyrel import config
from nyrel.emotion.pad import NEUTRAL, PADCoordinate

from nyrel.qc.log import DeltaLog, StateTag
from nyrel.safety.drift import DriftReading, breadth_collapse, measure_drift
from nyrel.substrate.items import MemoryItem

CHANNELS = ("main", "thought", "consolidation", "applied", "memory")
"""Every emotion quantity she has, watched (D-7DS)."""

MODES = {StateTag.GENESIS_ITERATION: "genesis", StateTag.NORMAL_TURN: "active",
         StateTag.SILENCE_ATTEMPT: "silence", StateTag.IDLE_MONOLOGUE: "idle"}
"""Which mode a logged step was in — the QC log's own tag, a fact about which state ran."""


def beyond(value: float, ceiling: float | None) -> float:
    """How far a [0, 1] signal goes past its measured healthy maximum, rescaled to [0, 1]; 0 with
    no measured maximum, or when the maximum is already 1 (nothing healthy can be exceeded)."""
    if ceiling is None or ceiling >= 1.0:
        return 0.0
    return max(0.0, value - ceiling) / (1.0 - ceiling)


def _pressure(value: float, ceiling: float | None) -> float:
    """How far an unbounded magnitude goes past its measured maximum, saturating toward 1."""
    if ceiling is None:
        return 0.0
    excess = max(0.0, value - ceiling) / ceiling
    return excess / (1.0 + excess)


def beyond_wandering(persistence: float, steps: int) -> float:
    """How far `persistence` exceeds what wandering gives over `steps` steps, in [0, 1].

    For n independent Gaussian steps (in one dimension or three) the expected net displacement
    is √n step-lengths against an expected path of n, so wandering reads about 1/√n. Persistence
    at or below that is no evidence of a push; above it, rescaled so a perfectly straight path
    still reads 1. With fewer than two steps there is no evidence either way: 0.
    """
    if steps < 2:
        return 0.0
    chance = 1.0 / math.sqrt(steps)
    return max(0.0, (persistence - chance) / (1.0 - chance))


def channel_series(log: DeltaLog) -> dict[str, list[tuple[PADCoordinate, str]]]:
    """Each channel's UPDATES, in order, each with the mode of the step it happened in.

    A value that did not change from the channel's previous point is not a new point: a channel
    standing still contributes nothing (no frozen readings). The emotions on her memories are
    all kept — every memory is one, even when two carry the same emotion — and zero-length steps
    between them carry no weight in what follows.
    """
    series: dict[str, list[tuple[PADCoordinate, str]]] = {name: [] for name in CHANNELS}

    def add(name: str, value: PADCoordinate | None, mode: str, *, changes_only: bool) -> None:
        if value is None:
            return
        points = series[name]
        if changes_only and points and points[-1][0] == value:
            return
        points.append((value, mode))

    for entry in log.entries:
        mode = MODES.get(entry.tag, "active")
        add("main", entry.main_emotion, mode, changes_only=True)
        add("thought", entry.self_referential_emotion, mode, changes_only=True)
        add("consolidation", entry.consolidation, mode, changes_only=True)
        add("applied", entry.applied, mode, changes_only=False)
        for value in entry.written:
            add("memory", value, mode, changes_only=False)
    return series


@dataclass(frozen=True, slots=True)
class ChannelReading:
    """What 7DS read in one channel. Every field is reported; `strength` and `direction` act."""

    name: str
    samples: int
    """Points in the window (its updates)."""
    moves: int
    """Steps of non-zero length among them — the n wandering is compared against."""
    drift: DriftReading
    persistence_beyond_wandering: float
    collapse: float
    layer1_raw: float
    """§13 Layer 1 on this channel: persistence beyond wandering, OR'd with breadth narrowing."""
    layer1_ceiling: float | None
    layer1: float
    """`layer1_raw` beyond its healthy maximum — what acts."""
    intensity: float
    """The latest value's distance from neutral, in PAD units."""
    intensity_ceiling: float | None
    intensity_pressure: float
    swing: float
    """The latest step's size, in PAD units (0 with fewer than two points)."""
    swing_mode: str | None
    swing_ceiling: float | None
    """The measured ceiling for this channel in the mode of that step, or None when none has
    been measured for that pair — reported, and then no pressure is applied."""
    swing_pressure: float
    reinforcement: float
    """The strongest single-axis push beyond wandering, in [0, 1], before any ceiling. Reported."""
    reinforcement_ceiling: float | None
    """The largest measured for this channel in the latest step's mode, or None if unmeasured."""
    reinforcement_pressure: float
    """How far `reinforcement` passes its ceiling, in [0, 1] — Layer 2's second trigger, acting."""
    reinforced_axis: str | None
    """Which axis ("pleasure", "arousal", "dominance") and which way ("+" / "-") — annotation."""
    strength: float
    direction: PADCoordinate


@dataclass(frozen=True, slots=True)
class RegulationState:
    drift: DriftReading
    """The overall reading the response uses: its `direction` is the strength-weighted
    direction of every channel. Kept as a `DriftReading` so the response is unchanged."""
    collapse: float
    """The largest breadth narrowing over the channels (signed). Reported."""
    ceiling_exceeded: bool
    """Whether any channel's latest swing passed its measured ceiling. Reported."""
    ceiling_pressure: float
    """The largest swing pressure over the channels. Reported; it acts through `strength`."""
    bias_strength: float
    """Continuous in [0, 1]: the strongest channel's strength. What the response acts through."""
    reinforcement: float = 0.0
    """The largest single-emotion reinforcement PRESSURE over the channels. Reported."""
    channels: tuple[ChannelReading, ...] = ()
    """Every channel's full reading — the monitoring record."""


_AXES = ("pleasure", "arousal", "dominance")


def _unit(vector: np.ndarray) -> PADCoordinate:
    norm = float(np.linalg.norm(vector))
    return NEUTRAL if norm == 0.0 else PADCoordinate.from_array(vector / norm)


class SevenDS:
    """Watches the whole substrate and biases what gets retrieved when it drifts."""

    def __init__(
        self,
        window: int = config.DRIFT_WINDOW,
        swing_ceilings: Mapping[str, float] | None = None,
        reinforcement_ceilings: Mapping[str, float] | None = None,
        layer1_ceilings: Mapping[str, float] | None = None,
        intensity_ceilings: Mapping[str, float] | None = None,
    ) -> None:
        if window < 2:
            raise ValueError(f"window must be at least 2, got {window}")
        swing = config.SEVENDS_SWING_CEILINGS if swing_ceilings is None else swing_ceilings
        reinforcement = (config.SEVENDS_REINFORCEMENT_CEILINGS if reinforcement_ceilings is None
                         else reinforcement_ceilings)
        for key, value in swing.items():
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"a swing ceiling must be a measured positive value, got {key}={value}")
        for key, value in reinforcement.items():
            if not (math.isfinite(value) and 0.0 <= value <= 1.0):
                raise ValueError(f"a reinforcement ceiling must be a measured value in [0, 1], got {key}={value}")
        layer1 = config.SEVENDS_LAYER1_CEILINGS if layer1_ceilings is None else layer1_ceilings
        intensity = config.SEVENDS_INTENSITY_CEILINGS if intensity_ceilings is None else intensity_ceilings
        for key, value in layer1.items():
            if not (math.isfinite(value) and 0.0 <= value <= 1.0):
                raise ValueError(f"a Layer 1 ceiling must be a measured value in [0, 1], got {key}={value}")
        for key, value in intensity.items():
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"an intensity ceiling must be a measured positive value, got {key}={value}")
        self._window = window
        self._ceilings = dict(swing)
        self._reinforcement_ceilings = dict(reinforcement)
        self._layer1_ceilings = dict(layer1)
        self._intensity_ceilings = dict(intensity)

    def _channel(self, name: str, points: list[tuple[PADCoordinate, str]]) -> ChannelReading:
        window = points[-self._window:]
        values = [value for value, _ in window]
        arrays = np.array([value.to_array() for value in values]) if values else np.zeros((0, 3))
        steps = np.diff(arrays, axis=0) if len(arrays) > 1 else np.zeros((0, 3))
        moving = steps[np.linalg.norm(steps, axis=1) > 0.0] if len(steps) else steps
        moves = int(len(moving))

        drift = measure_drift(values)
        persistence = beyond_wandering(drift.persistence, moves)
        collapse = breadth_collapse(values)
        layer1_raw = combine_drift_signals(persistence, collapse)
        mode = window[-1][1] if window else None
        layer1_ceiling = self._layer1_ceilings.get(f"{name}/{mode}")
        layer1 = beyond(layer1_raw, layer1_ceiling)
        intensity = float(np.linalg.norm(arrays[-1])) if len(arrays) else 0.0
        intensity_ceiling = self._intensity_ceilings.get(f"{name}/{mode}")
        intensity_pressure = _pressure(intensity, intensity_ceiling)

        swing, swing_mode, ceiling, pressure = 0.0, None, None, 0.0
        swing_direction = np.zeros(3)
        if len(steps):
            swing_direction = steps[-1]
            swing = float(np.linalg.norm(steps[-1]))
            swing_mode = window[-1][1]
            ceiling = self._ceilings.get(f"{name}/{swing_mode}")
            pressure = _pressure(swing, ceiling)

        reinforcement, axis_name, axis_direction = 0.0, None, np.zeros(3)
        if moves >= 2:
            for axis in range(3):
                path = float(np.abs(moving[:, axis]).sum())
                if path == 0.0:
                    continue
                net = float(moving[:, axis].sum())
                value = beyond_wandering(abs(net) / path, int(np.count_nonzero(moving[:, axis])))
                if value > reinforcement:
                    reinforcement = value
                    axis_name = f"{_AXES[axis]}{'+' if net > 0 else '-'}"
                    axis_direction = np.zeros(3)
                    axis_direction[axis] = 1.0 if net > 0 else -1.0

        reinforcement_ceiling, reinforcement_pressure = None, 0.0
        if window:
            reinforcement_ceiling = self._reinforcement_ceilings.get(f"{name}/{window[-1][1]}")
            reinforcement_pressure = beyond(reinforcement, reinforcement_ceiling)

        # Layer 2 scales the same response up: a soft OR, never above 1, never a switch.
        strength = 1.0 - ((1.0 - layer1) * (1.0 - pressure) * (1.0 - intensity_pressure)
                          * (1.0 - reinforcement_pressure))
        latest = arrays[-1] if len(arrays) else np.zeros(3)
        direction = _unit(layer1 * drift.direction.to_array()
                          + pressure * (swing_direction / (np.linalg.norm(swing_direction) or 1.0))
                          + intensity_pressure * (latest / (np.linalg.norm(latest) or 1.0))
                          + reinforcement_pressure * axis_direction)
        return ChannelReading(
            name=name, samples=len(values), moves=moves, drift=drift,
            persistence_beyond_wandering=persistence, collapse=collapse, layer1_raw=layer1_raw,
            layer1_ceiling=layer1_ceiling, layer1=layer1, intensity=intensity,
            intensity_ceiling=intensity_ceiling, intensity_pressure=intensity_pressure,
            swing=swing, swing_mode=swing_mode, swing_ceiling=ceiling, swing_pressure=pressure,
            reinforcement=reinforcement, reinforcement_ceiling=reinforcement_ceiling,
            reinforcement_pressure=reinforcement_pressure, reinforced_axis=axis_name,
            strength=strength, direction=direction,
        )

    def assess(self, log: DeltaLog) -> RegulationState:
        """Read every channel on its live updates and combine them (D-7DS).

        The strongest channel sets the strength — any one drifting is sufficient evidence — and
        the direction to pull against is every channel's direction weighted by its strength.
        """
        readings = tuple(self._channel(name, points) for name, points in channel_series(log).items())
        strength = max((r.strength for r in readings), default=0.0)
        weighted = sum((r.strength * r.direction.to_array() for r in readings), np.zeros(3))
        direction = _unit(weighted)
        strongest = max(readings, key=lambda r: r.strength) if readings else None
        drift = DriftReading(
            persistence=max((r.persistence_beyond_wandering for r in readings), default=0.0),
            breadth=strongest.drift.breadth if strongest else 0.0,
            direction=direction,
            path_length=strongest.drift.path_length if strongest else 0.0,
            samples=strongest.samples if strongest else 0,
        )
        return RegulationState(
            drift=drift,
            collapse=max((r.collapse for r in readings), default=0.0),
            ceiling_exceeded=any(r.swing_pressure > 0.0 or r.intensity_pressure > 0.0 for r in readings),
            ceiling_pressure=max((max(r.swing_pressure, r.intensity_pressure) for r in readings),
                                 default=0.0),
            bias_strength=strength,
            reinforcement=max((r.reinforcement_pressure for r in readings), default=0.0),
            channels=readings,
        )

    def retrieval_bias(
        self,
        state: RegulationState,
        items: Sequence[MemoryItem],
        relevance: Sequence[float] | None = None,
    ) -> list[tuple[MemoryItem, float]]:
        """Score every item for counterbalancing retrieval. Never filters.

        `relevance`, one value per item, is what each item would score with no bias at all
        (D6: its similarity to what was last on her mind). The bias then blends FROM that
        relevance toward the counterweight, where it used to blend from "every item equal".
        The form is unchanged — `(1 - s) * base + s * counterweight` — only the base is: so at
        zero drift the scores are exactly the relevance and 7DS changes nothing, and under
        drift counterbalancing material rises even when it resembles nothing she was just
        thinking. That second half is the point. D6 surfaces by relevance to a floor; if the
        bias only reordered what relevance had already let through, a drifting loop would be
        offered nothing but its own rumination, and §13's one lever would be gone.
        With `relevance` omitted the base is uniform 1.0, as before D6.

        Two gradients, both already present in the substrate:

        * **Against the drift direction** — an item whose emotion sits opposite
          the measured drift pulls back hardest. Scaled by the largest
          projection that direction admits, so the full [0, 1] range is used and
          strongly-opposed items rank above merely-opposed ones. A clamp here
          previously collapsed every strongly-opposed item onto the same value.
        * **Toward lower self-referentiality** — externally-originated material
          the drifting process did not author.

        Returned scores are a *bias*, and at zero drift they are exactly the relevance passed
        in (uniform 1.0 when none is), so nothing is preferred until there is something to
        counterbalance. The
        caller ranks by these and takes what its budget allows; excluding items
        here would be the hard boundary §7 forbids.
        """
        if relevance is not None and len(relevance) != len(items):
            raise ValueError(f"{len(items)} items but {len(relevance)} relevance values")
        scored: list[tuple[MemoryItem, float]] = []
        for index, item in enumerate(items):
            base = 1.0 if relevance is None else relevance[index]
            # Opposition in [0, 1], and genuinely spanning it: 1 when the item's
            # emotion points as far against the drift as any coordinate could,
            # 0 when it points as far along it.
            projection = float(
                item.pad.to_array() @ state.drift.direction.to_array()
            )
            opposition = 0.5 * (
                1.0 - _normalised_projection(projection, state.drift.direction)
            )
            external = 1.0 - item.self_referentiality

            counterweight = opposition * external
            # Blend from the unbiased score toward the counterweight by bias
            # strength, so the bias arrives continuously rather than switching on.
            scored.append(
                (item, (1.0 - state.bias_strength) * base + state.bias_strength * counterweight)
            )
        return scored

def describe(state: RegulationState, mode: str) -> str:
    """One line for the monitoring log: every channel's RAW reading, and the strength.

    The watch-and-report record of ruling S5 (2026-10-20): while the pull is off this line is
    what 7DS produces. Raw values only, because with the ceilings withdrawn (S2) every
    ceiling-based field reads 0 by construction and would only look like information.
    """
    parts = [
        f"{c.name}(n={c.samples} persistence={c.persistence_beyond_wandering:.3f} "
        f"collapse={c.collapse:+.3f} layer1={c.layer1_raw:.3f} swing={c.swing:.3f} "
        f"intensity={c.intensity:.3f} reinforcement={c.reinforcement:.3f} axis={c.reinforced_axis or '-'})"
        for c in state.channels
    ]
    return f"7DS after a {mode} step: strength={state.bias_strength:.3f} " + " ".join(parts)


def combine_drift_signals(persistence: float, collapse: float) -> float:
    """Combine directional persistence with signed breadth change.

    `max(p, c⁺) × (1 + c⁻)` — an OR over the evidence-for-drift side, and a
    multiplicative attenuation from the evidence-against side. See `assess` for
    the reasoning and §18.36 for the specification change that forced it.

    Three properties, all by construction rather than by clamping:

    * at `c = 0` it reduces to exactly `max(p, 0)` = `p`, so nothing jumps
      across the sign change;
    * at `c = -1` it is exactly 0, full attenuation;
    * it stays within [0, 1] for `p ∈ [0, 1]`, `c ∈ [-1, 1]`.
    """
    return max(persistence, max(collapse, 0.0)) * (1.0 + min(collapse, 0.0))


def _normalised_projection(projection: float, direction: PADCoordinate) -> float:
    """Scale a projection by the largest one that direction could produce.

    **This replaces a clamp, and the clamp was destroying real information.** Its
    predecessor claimed to guard "floating-point overshoot only", which was
    false: the projection of a coordinate onto a *unit* direction reaches
    ±sqrt(3) ≈ 1.732 whenever the drift is not axis-aligned, which is the usual
    case. Measured against a diagonal drift, items at -0.6, -0.9 and -1.0 per
    axis projected to -1.039, -1.559 and -1.732 and *all three* clamped to
    exactly -1.0 — identical opposition for three visibly different degrees of
    it, inside the mechanism whose only job is ranking by opposition. Precisely
    the flattening the arousal-scale guard exists to prevent, one layer up.

    The divisor is the exact maximum for *this* direction — the L1 norm of the
    unit direction vector, since the extreme of `v · n` over the coordinate cube
    is attained at a corner. That is between 1.0 (axis-aligned) and sqrt(3)
    (fully diagonal). A fixed sqrt(3) would preserve ordering too, but would
    leave axis-aligned drift using only 58% of the available range; normalising
    per direction means the full range is used whatever the direction, which is
    what ranking resolution actually needs. Opposition is only ever compared
    within a single call against one direction, so scaling per direction costs
    no comparability.
    """
    reach = float(np.abs(direction.to_array()).sum())
    return projection / (reach + config.DRIFT_EPSILON)
