"""Relative convergence against a measured resting baseline (§10).

    a pass is LOW when   current_delta <= k * (recent resting-state delta average)
    she has SETTLED when the low passes at the end of the log form an unbroken run at
                         least as long as everything before it in this stretch of thinking

The second line is B3 (2026-10-02); see `Settling`. Before it, the first line alone was
convergence, and everything below that says "converged" about a single delta describes
what is now called a low pass. The measurements recorded below were taken under that
one-pass rule and are kept as taken.

One instrument, three applications: genesis convergence, silence-escalation's
give-up point, and §13's regulation check. Each gets its own `k` — §18.1 asks
for room for two even if they end up identical, and §13 is the third.

**Which entries feed the baseline.** The baseline averages the most recent
entries in the log *regardless of tag*. This was not the only available reading
of §10's "recent resting-state delta average", and the alternatives were ruled
out for concrete reasons:

* Averaging only idle-monologue entries — the literal quiet floor — makes genesis
  convergence impossible. Micro-AI #3 never runs during GENESIS (§9), so there
  are no idle entries yet, the baseline is zero, the threshold is zero, and a
  delta that §10 guarantees is never zero can never fall below it.
* Averaging only entries sharing the current tag is more attractive: each
  application would self-calibrate within its own regime. But it would also
  silently pre-correct §18.8's genesis→active skew, and that skew is supposed to
  be measured before anything is done about it. It stays on the table as the
  natural candidate fix *if* the measurement shows a real problem.

**Convergence compares a raw magnitude against a raw baseline (revised at build
time).** Both sides un-normalised, so the ratio is still dimensionless, `k`
still means one thing everywhere, and no absolute quantity appears anywhere —
this is not raw magnitude against a fixed threshold, which would reintroduce the
scale the design removed.

The reason is upstream of the baseline. The normalising scale is measured from
the same delta stream, so a settling process has its trend divided out of the
*numerator* before the ratio is formed, and no baseline horizon can recover it.

**What that costs is discrimination, not firing** — and the distinction matters,
because this docstring previously claimed the normalised comparison "could never
fire". That was measured against a stub whose content vector stopped moving
after one write, and it is wrong; see §18.26. Measured over **stub genesis
traces** (not real ones, as this previously said), replaying the check at every
window length:

| settling | w=8 | w=16 | w=32 | w=64 | unbounded |
|---|---|---|---|---|---|
| 0.3 / 0.5 / 0.6 / 0.8 | iter 9 | iter 9 | iter 9 | iter 9 | iter 9 |
| 0.95 | iter 21 | iter 21 | never | never | never |

against raw magnitudes, where the window becomes operative:

| settling | w=8 | w=16 | w=32 | w=64 | unbounded |
|---|---|---|---|---|---|
| 0.3 / 0.5 | iter 3 | iter 3 | iter 3 | iter 3 | iter 3 |
| 0.6 / 0.8 | never | iter 9 | iter 9 | iter 9 | iter 9 |
| 0.95 | never | never | never | never | never |

Raw returns `3, 3, 9, 9, never` — ordered by how fast the reasoner settles.
Normalised returns `9, 9, 9, 9` — it fires, and carries no information about
which reasoner produced it, because the trend is gone from the numerator before
the ratio exists. That is the reason for the raw comparison.

**Ordering: record the current delta into the log, then check against it.**
This module specified the opposite for most of the project's life, reasoning
that a delta inside its own baseline is being judged partly against itself.
**Measured, that reasoning is wrong**, and it was the docstring rather than the
code that was corrected — see §18.37.

Excluding the current delta means that at iteration 2 the baseline is a single
cold-start observation, which is anomalously large because the store went from
empty to one item. Everything then looks converged against it: measured across
settling rates 0.3 through 1.0, *every* rate converged at iteration 2 including
the pathological reasoner that never settles at all, so the check lost its
discrimination entirely. Including it restores the property §6 requires — the
non-settling reasoner's ratio climbs 1.0018, 1.2232, 1.4166, 1.5318 and never
converges, while a settling one clears the bar at 0.8941.

The `DeltaMeter` precedent cited in the original wording turns out to have been
the right analogy after all. Including an observation in its own reference is
this project's established answer to cold start (§18.4), and it is doing the
same work here: it is what makes the comparison "has this delta dropped relative
to history" rather than "is this delta smaller than one earlier transient".

**On returning a boolean.** Convergence is one of the few places a hard yes/no
is correct rather than a discretisation to be avoided: it is a decision the
state machine acts on, not a continuous value being snapped mid-pipeline. What
the project's principle actually protects is the *criterion* — the threshold is
measured from the instance's own history rather than set by the AI's own
conclusion. The continuous ratio is returned alongside regardless, so callers
that want gradient information (how close escalation is getting, for instance)
never have to reach for the boolean.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nyrel import config
from nyrel.qc.delta import content_moved as _content_moved
from nyrel.qc.log import DeltaEntry, DeltaLog


@dataclass(frozen=True, slots=True)
class ConvergenceReading:
    """One pass against §10's test. Since B3 this is the per-pass half of settling: a pass
    that is `low`. Whether she has SETTLED is `settled`, which asks that lows hold."""

    magnitude: float
    baseline: float
    threshold: float
    ratio: float
    """magnitude / threshold. Continuous, and reported as measured.

    Infinite while no baseline exists yet. **Below 1.0 is necessary but not
    sufficient for `low`**: a zero magnitude gives ratio 0.0 and is not low,
    because a delta of exactly zero is a missing measurement rather
    than a small one. See `check_convergence`."""
    low: bool
    """This one delta is at most `k` times the recent average (and is a real measurement).
    Named `converged` before B3, when one low pass was the whole of convergence."""


@dataclass(frozen=True, slots=True)
class Settling:
    """Whether she has settled (B3, 2026-10-02): lows that HOLD.

    One low delta is not settling. Measured before B3: a reasoner that never settles but
    reacts irregularly produced one low delta by chance at pass 13 and was declared
    converged (§18.128). So the low passes must form an unbroken run up to now, and the
    run must be long enough.

    **How long is read from her own log, and no length is written anywhere:** the run of
    low passes must be at least as long as everything that came before it in this stretch
    of thinking — she has been still for as long as she was moving. One chance dip after
    twelve unsettled passes is one against twelve and settles nothing; two low passes after
    two unsettled ones do. A stretch is the unbroken tail of the log carrying one state tag
    (this genesis; this silence), so a silence is not asked to outlast the conversation
    before it.

    This reading of "a run whose length is measured from her own log" is mine, not the
    ruling's wording — kept as the INTERIM rule by the lead's ruling of 2026-10-13 (register 6.3a).
    """

    low: bool
    """The latest pass is low."""
    run: int
    """How many passes, up to and including the latest, have been low without a break."""
    stretch: int
    """How many passes this stretch of thinking holds so far (within the window)."""
    settled: bool
    """`run` is at least half of `stretch`. The decision the state machine acts on."""


def _raw_baseline(entries: tuple[DeltaEntry, ...] | list[DeltaEntry]) -> float:
    """Mean un-normalised magnitude of `entries`, leaving out any that measured arrival."""
    recent = [entry for entry in entries if not entry.measures_arrival]
    if not recent:
        return 0.0
    return sum(float(np.linalg.norm(entry.raw)) for entry in recent) / len(recent)


def _is_low(magnitude: float, threshold: float, content_moved: bool) -> bool:
    """§10's per-pass test, in one place for the live check and the replay of the log.

    Three guards, one statement: a low reading needs a real measurement on each side of the
    comparison (see `check_convergence` for the measurements behind each)."""
    return content_moved and magnitude > 0.0 and threshold > 0.0 and magnitude <= threshold


def settled(
    log: DeltaLog, k: float, window: int = config.CONVERGENCE_RAW_WINDOW
) -> Settling:
    """Whether the passes at the end of `log` are settling. Reads the log and nothing else.

    The log must already hold the pass being judged (the ordering this module requires —
    record, then check). Every pass's own low reading is recomputed from the log exactly as
    it was computed when the pass happened: its raw magnitude against `k` times the average
    of the window that ended at it. So nothing has to be remembered beside the log, and a
    restart with the persisted log gives the same answer.
    """
    if k <= 0.0:
        raise ValueError(f"k must be positive, got {k}")
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    entries = log.recent(2 * window)
    if not entries:
        return Settling(low=False, run=0, stretch=0, settled=False)

    oldest = max(0, len(entries) - window)
    start = len(entries)
    while start > oldest and entries[start - 1].tag is entries[-1].tag:
        start -= 1
    stretch = len(entries) - start

    run = 0
    for index in range(len(entries) - 1, start - 1, -1):
        entry = entries[index]
        threshold = k * _raw_baseline(entries[max(0, index - window + 1): index + 1])
        if not _is_low(float(np.linalg.norm(entry.raw)), threshold,
                       _content_moved(np.asarray(entry.raw))):
            break
        run += 1
    return Settling(low=run > 0, run=run, stretch=stretch,
                    settled=run > 0 and 2 * run >= stretch)


def raw_resting_baseline(
    log: DeltaLog, window: int = config.CONVERGENCE_RAW_WINDOW
) -> float:
    """Mean *un-normalised* magnitude over the most recent `window` entries,
    excluding any that measured state arriving rather than changing.

    Convergence's baseline, and only convergence's. §7's self-referentiality
    weight keeps comparing a normalised magnitude against `resting_baseline`
    below — the two must not be crossed, since a normalised numerator over a raw
    denominator is a ratio of unlike quantities.

    **Entries flagged `measures_arrival` are not averaged in (§18.88).** This is
    a distribution of *change* magnitudes, and a pass that began with an empty
    store did not measure a change: its components are the difference between no
    state and the first state there has ever been — centroids from the origin,
    the self-referentiality mean from the empty-store limit, the content
    signature from zero. Nothing became something, which is a different kind of
    event from something becoming something else, and averaging the two together
    makes the reference a mixture of two quantities. The entry itself is kept in
    full: §6 requires nothing measured be discarded, and this changes only what
    the *reference* is built from.

    The exclusion is expressed on the entry rather than on a position, so it
    holds wherever the condition arises and nowhere it does not. In practice only
    genesis's first pass can satisfy it — every other path runs against a store
    that already has items — so silence escalation's baseline is untouched.

    Returns 0.0 when the window contains nothing but arrival entries, the same
    reading as an empty log: no history to compare against yet.
    """
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    return _raw_baseline(log.recent(window))


def resting_baseline(
    log: DeltaLog, window: int = config.CONVERGENCE_BASELINE_WINDOW
) -> float:
    """Mean normalised magnitude over the most recent `window` entries.

    Derived from the log rather than tracked separately, so there is one source
    of truth and the baseline survives a restart for free with the persisted
    log. Returns 0.0 for an empty log — which makes the threshold zero and
    convergence impossible until there is history, without needing a branch to
    say so.
    """
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    recent = log.recent(window)
    if not recent:
        return 0.0
    return sum(entry.magnitude for entry in recent) / len(recent)


def check_convergence(
    raw_magnitude: float,
    log: DeltaLog,
    k: float,
    window: int = config.CONVERGENCE_RAW_WINDOW,
    *,
    content_moved: bool = True,
) -> ConvergenceReading:
    """Compare a *raw* delta magnitude against `k` times the raw resting baseline.

    Both sides un-normalised — see the module docstring for the measurement that
    forced that, and for why a longer baseline window could not fix it.

    Since B3 this is the test of ONE pass (`low`), kept for a caller holding a magnitude
    to ask about. The state machine acts on `settled`, which applies this same test to the
    passes in the log and asks that the lows hold.
    """
    if k <= 0.0:
        raise ValueError(f"k must be positive, got {k}")

    magnitude = raw_magnitude
    baseline = raw_resting_baseline(log, window)
    threshold = k * baseline
    # Guarding division, not branching on behaviour: with no baseline the ratio
    # is unbounded and `converged` is False either way.
    ratio = magnitude / threshold if threshold > 0.0 else math.inf

    # **A zero delta is not convergence.** `magnitude <= threshold` alone made
    # `0.0 <= 0.0` true, so an instance that moved by nothing at all reported
    # convergence on its very first comparison — and with a positive baseline a
    # zero magnitude still reported the strongest convergence available.
    #
    # §10 guarantees the delta never reaches true zero: ambient amplitude is
    # never literally silent and Micro-AI #3 keeps writing. So zero does not
    # mean "settled", it means the guarantee has been violated and there is
    # nothing to judge — measured, a model that emits a coordinate and no prose
    # produces exactly this, and genesis then "converged" at iteration 2 on a
    # raw magnitude of 0.0 (§18.27).
    #
    # Both guards are the same statement, not two: convergence requires a real
    # measurement on each side of the comparison.
    #
    # `content_moved` is the third, and it is the one that actually catches the
    # observed case. The degenerate delta measures 1.6487e-09 rather than zero —
    # the write's own weight arriving in the self-referentiality component, which
    # carried the cumulative mass when that figure was measured and carries the
    # mean since §18.88 — so a magnitude guard alone does not see it. What
    # distinguishes it is *structural* and needs no threshold: the delta has no
    # contribution from what was written.
    # See `nyrel.qc.delta.content_moved` for the algebraic condition.
    #
    # Defaulting to True is the permissive choice on purpose: a caller holding
    # a magnitude but no `StateDelta` must not be silently made stricter by a
    # guard it never opted into. Both values are asserted in the suite.
    return ConvergenceReading(
        magnitude=magnitude,
        baseline=baseline,
        threshold=threshold,
        ratio=ratio,
        low=_is_low(magnitude, threshold, content_moved),
    )
