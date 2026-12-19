"""The timestamped, state-tagged delta log (§10, §18.1).

§18.1 makes this a design-stage prerequisite rather than a convenience: every
delta must be logged with a timestamp and a tag for which state produced it, or
the post-build calibration pass has nothing to calibrate against. The tag is
what makes it possible to ask whether genesis iterations, ordinary turns,
silence attempts and idle monologue actually occupy different delta regimes —
which §18.8 turns on.

Tags are a discrete enum, and legitimately so: they record which state machine
state was running, a fact about the system, not a continuous quantity being
snapped to a label. The magnitude beside them stays continuous.

The log also stores each delta's **raw** per-component vector, not just its
magnitude. Calibration (§18) will want to re-normalise history under different
assumptions, and magnitudes alone cannot be un-normalised after the fact.

**Entries also carry the emotional coordinates themselves, not only deltas.**
§13's drift detection needs a *trajectory* — directional persistence is net
displacement over path length, and breadth is the spread of coordinates visited
— and neither can be recovered from differences alone without integrating from a
starting point the log never recorded, accumulating error as it went. A rolling
buffer in 7DS was the alternative and was rejected: it would have to be sized
before §18.13 calibrates the window length, committing to a guessed parameter,
whereas coordinates in an append-only log let any window be measured
retrospectively from real data. Keeping one store also avoids two
representations of one quantity, which is the divergence that produced the
consolidation flattening artifact (§11).

Both coordinates are stored. Main alone would leave Micro-AI #3's idle drift
invisible, recreating exactly the blind spot §13's substrate-monitoring revision
exists to close. Not the full state vector — its components carry different
normalisations, so a path length over it would not be a meaningful quantity.
Readout space, per CLAUDE.md's canonical-coordinate rule.

**Sense of time** is reconstructed from this log (§10) — the AI infers duration
from how much its own state has changed since the last entry, rather than from
an injected clock fact. Hence timestamps here are infrastructure metadata; the
AI's own temporal reasoning is expected to read the deltas, not the clock.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from nyrel import config
from nyrel.emotion.pad import NEUTRAL, PADCoordinate
from nyrel.qc.delta import StateDelta


def _pad_or_none(values):
    return None if values is None else PADCoordinate.from_array(values)


class StateTag(Enum):
    """Which state produced a delta (§18.1)."""

    GENESIS_ITERATION = "genesis_iteration"
    NORMAL_TURN = "normal_turn"
    SILENCE_ATTEMPT = "silence_attempt"
    IDLE_MONOLOGUE = "idle_monologue"


@dataclass(frozen=True, slots=True)
class DeltaEntry:
    timestamp: float
    tag: StateTag
    magnitude: float
    raw: tuple[float, ...]

    main_emotion: PADCoordinate = NEUTRAL
    """Main emotional pattern at this entry, in readout space."""

    self_referential_emotion: PADCoordinate = NEUTRAL
    """Self-referential emotion at this entry, in readout space. Stored
    alongside the main coordinate so Micro-AI #3's idle drift is visible."""

    self_referentiality_mean: float | None = None
    """Mean `self_referentiality` over the store as it stood at this entry.

    The same 0-1 quantity every `MemoryItem` carries, averaged — `snapshot()`
    computes it as `mass / len(items)`. It is recorded because `raw` carries the
    per-component *change* in the state vector, so `raw[12]` is the change in
    this mean and not the mean itself; there was previously no way to recover
    the value at any past entry, and integrating the deltas would need a seed
    and would mis-handle `measures_arrival`.

    **`None` means NOT RECORDED, and must never be coerced to 0.0.** Zero is the
    empty-store limit — a real reading that means "there are no items to
    average" — so substituting it for an absent measurement would put a
    fabricated value in the range of genuine ones, which is the failure §18.24
    exists to prevent. Entries from logs written before this field existed, and
    any caller that does not supply it, carry `None`, and a consumer that cannot
    render `None` must render nothing rather than pick a number.
    """

    consolidation: PADCoordinate | None = None
    """The consolidated pattern's readout at this entry (never the private accumulator), for 7DS
    (D-7DS, 2026-10-19). None for entries logged before this field existed: not recorded."""

    applied: PADCoordinate | None = None
    """The emotion DECIDED at this step — a turn's or a thought's — or None when the step decided
    none. For 7DS (D-7DS)."""

    written: tuple[PADCoordinate, ...] = ()
    """The emotions written onto memory items at this step, in order (a turn writes two, a
    thought one). For 7DS (D-7DS)."""

    measures_arrival: bool = False
    """This delta measured state *arriving*, not state *changing* (§18.88).

    True only for a pass that began with nothing in the store: the components it
    reports are the difference between an empty substrate and a substrate with
    one item in it — centroids from the origin to a real coordinate, the
    self-referentiality mean from the empty-store limit to a real weight, the
    content signature from zero to a real vector. None of those is a change; they
    are the first values there have ever been.

    **The entry is still recorded in full.** §6 requires that nothing measured is
    discarded, and §10's log is the record of what happened. What the flag
    changes is only whether the entry belongs in a *distribution of change
    magnitudes* — see `convergence.raw_resting_baseline`. A tag would not carry
    this: tags record which state was running, and every genesis pass runs in the
    same state.
    """


class DeltaLog:
    """Append-only log of measured deltas."""

    def __init__(self) -> None:
        self._entries: list[DeltaEntry] = []

    def record(
        self,
        delta: StateDelta,
        tag: StateTag,
        timestamp: float | None = None,
        main_emotion: PADCoordinate = NEUTRAL,
        self_referential_emotion: PADCoordinate = NEUTRAL,
        self_referentiality_mean: float | None = None,
        measures_arrival: bool = False,
        consolidation: PADCoordinate | None = None,
        applied: PADCoordinate | None = None,
        written: tuple[PADCoordinate, ...] = (),
    ) -> DeltaEntry:
        entry = DeltaEntry(
            timestamp=time.time() if timestamp is None else timestamp,
            tag=tag,
            magnitude=delta.magnitude,
            raw=tuple(float(component) for component in delta.raw),
            main_emotion=main_emotion,
            self_referential_emotion=self_referential_emotion,
            self_referentiality_mean=self_referentiality_mean,
            measures_arrival=measures_arrival,
            consolidation=consolidation,
            applied=applied,
            written=tuple(written),
        )
        self._entries.append(entry)
        return entry

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> tuple[DeltaEntry, ...]:
        return tuple(self._entries)

    def recent(self, count: int) -> tuple[DeltaEntry, ...]:
        """The most recent `count` entries, oldest first. Fewer if the log is shorter."""
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        if count == 0:
            return ()
        return tuple(self._entries[-count:])

    def with_tag(self, tag: StateTag) -> tuple[DeltaEntry, ...]:
        return tuple(entry for entry in self._entries if entry.tag is tag)

    def magnitudes(self) -> np.ndarray:
        """The **normalised** magnitude series — each delta in units of its own
        component scales. What §7's weighting and §18's calibration read."""
        return np.array([entry.magnitude for entry in self._entries], dtype=float)

    def raw_magnitudes(self) -> np.ndarray:
        """The **un-normalised** magnitude series. What convergence runs on.

        Recomputed from each entry's stored `raw` vector rather than kept as a
        field, so there is one stored quantity and no second representation to
        diverge from it (the §11 flattening lesson).

        This exists because its absence is how the normalised/raw distinction
        stayed invisible: `magnitudes()` was the only series accessor, while
        every convergence check — genesis, silence escalation, §13's regulation
        — compares `raw_magnitude`. Reading the wrong series is a mistake the
        types cannot catch, since both are float arrays of the same length, and
        the two disagree in shape as well as scale: measured over one five-entry
        run, normalised [4.000, 2.342, 1.878, 6.253, 2.980] against raw
        [1.667, 0.766, 0.543, 1.256, 0.839].
        """
        return np.array(
            [float(np.linalg.norm(entry.raw)) for entry in self._entries],
            dtype=float,
        )

    def trajectory(
        self, view: float, count: int | None = None
    ) -> tuple[PADCoordinate, ...]:
        """The coordinate path over the most recent `count` entries.

        `view` places the reader on the transition wall exactly as the
        substrate's does: 0.0 reads the main coordinate, 1.0 the
        self-referential one, and intermediate positions blend, so an EAL
        instance measures drift over the side it actually operates on.
        """
        if not 0.0 <= view <= 1.0:
            raise ValueError(f"view must be in [0, 1], got {view}")
        entries = self._entries if count is None else self.recent(count)
        return tuple(
            entry.main_emotion.blend(entry.self_referential_emotion, view)
            for entry in entries
        )

    # ── Persistence ─────────────────────────────────────────────────────────
    # JSON Lines: the log is append-only and unbounded, so a format that can be
    # appended to and read incrementally matters more here than it does for the
    # substrate's single JSON document. The same records also travel inside her
    # whole-state save (L5, `Orchestrator.save`), through `to_records`/`from_records`.

    def to_records(self) -> list[dict]:
        return [
            {
                "timestamp": entry.timestamp,
                "tag": entry.tag.value,
                "magnitude": entry.magnitude,
                "raw": list(entry.raw),
                "main_emotion": list(entry.main_emotion.to_array()),
                "self_referential_emotion": list(
                    entry.self_referential_emotion.to_array()
                ),
                "self_referentiality_mean": entry.self_referentiality_mean,
                "measures_arrival": entry.measures_arrival,
                "consolidation": None if entry.consolidation is None else list(entry.consolidation.to_array()),
                "applied": None if entry.applied is None else list(entry.applied.to_array()),
                "written": [list(value.to_array()) for value in entry.written],
            }
            for entry in self._entries
        ]

    @classmethod
    def from_records(cls, records) -> "DeltaLog":
        log = cls()
        for record in records:
            log._entries.append(
                DeltaEntry(
                    timestamp=record["timestamp"],
                    tag=StateTag(record["tag"]),
                    magnitude=record["magnitude"],
                    raw=tuple(record["raw"]),
                    main_emotion=PADCoordinate.from_array(record["main_emotion"]),
                    self_referential_emotion=PADCoordinate.from_array(
                        record["self_referential_emotion"]
                    ),
                    # Absent in logs written before this field existed. `None`
                    # is the only honest reading: unlike `measures_arrival`,
                    # where False is what those entries actually were, there is
                    # no value that means "the mean at this entry" for a log
                    # that never stored one. 0.0 would be the empty-store
                    # reading and would be indistinguishable from a real one.
                    self_referentiality_mean=record.get(
                        "self_referentiality_mean", None
                    ),
                    # Absent in logs written before §18.88's arrival flag existed.
                    # False is the right reading for them: every such entry was
                    # already being counted as a change.
                    measures_arrival=record.get("measures_arrival", False),
                    # Absent in logs written before D-7DS (2026-10-19): not recorded, so 7DS sees
                    # no update in those channels for those entries — absence, never a value.
                    consolidation=_pad_or_none(record.get("consolidation")),
                    applied=_pad_or_none(record.get("applied")),
                    written=tuple(PADCoordinate.from_array(v) for v in record.get("written", [])),
                )
            )
        return log

    def save(self, path: Path = config.QC_LOG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(record) for record in self.to_records()]
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path = config.QC_LOG_PATH) -> "DeltaLog":
        if not path.exists():
            return cls()
        return cls.from_records(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
