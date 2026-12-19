import math

import numpy as np
import pytest

from nyrel import config
from nyrel.qc.convergence import check_convergence, resting_baseline
from nyrel.qc.delta import StateDelta
from nyrel.qc.log import DeltaLog, StateTag


def delta(magnitude):
    raw = np.full(13, magnitude / np.sqrt(13))
    return StateDelta(raw=raw, normalized=raw, magnitude=magnitude)


def log_of(magnitudes, tag=StateTag.NORMAL_TURN):
    log = DeltaLog()
    for magnitude in magnitudes:
        log.record(delta(magnitude), tag)
    return log


def test_baseline_is_the_mean_of_recent_magnitudes():
    assert resting_baseline(log_of([1.0, 2.0, 3.0])) == pytest.approx(2.0)


def test_baseline_only_looks_back_one_window():
    log = log_of([100.0, 100.0, 1.0, 1.0])
    assert resting_baseline(log, window=2) == pytest.approx(1.0)


def test_an_empty_log_cannot_converge():
    # Threshold is zero, and §10 guarantees the delta never is — so the state
    # machine simply cannot converge before it has any history, with no branch
    # needed to say so.
    reading = check_convergence(0.001, DeltaLog(), k=0.5)
    assert reading.baseline == 0.0
    assert reading.low is False
    assert reading.ratio == math.inf


def test_converges_when_the_delta_falls_below_k_times_baseline():
    log = log_of([1.0] * 4)
    assert check_convergence(0.4, log, k=0.5).low is True
    assert check_convergence(0.6, log, k=0.5).low is False


def test_the_boundary_is_inclusive():
    log = log_of([1.0] * 4)
    assert check_convergence(0.5, log, k=0.5).low is True


def test_ratio_is_continuous_and_crosses_one_at_convergence():
    log = log_of([1.0] * 4)
    below = check_convergence(0.25, log, k=0.5)
    above = check_convergence(1.0, log, k=0.5)
    assert below.ratio < 1.0 <= above.ratio
    assert below.low and not above.low


def test_the_threshold_self_calibrates_to_a_noisier_instance():
    # Same absolute delta, different measured history: a noisy instance gets a
    # wider effective range automatically, which is the point of a relative
    # threshold.
    quiet = check_convergence(1.0, log_of([0.5] * 8), k=0.5)
    noisy = check_convergence(1.0, log_of([10.0] * 8), k=0.5)
    assert not quiet.low
    assert noisy.low


def test_the_baseline_ignores_tags():
    # Deliberate: averaging only idle-monologue entries would make genesis
    # convergence impossible, and averaging only same-tag entries would silently
    # pre-correct §18.8's skew before it has been measured.
    genesis = log_of([2.0] * 4, tag=StateTag.GENESIS_ITERATION)
    mixed = log_of([2.0] * 4, tag=StateTag.IDLE_MONOLOGUE)
    assert resting_baseline(genesis) == resting_baseline(mixed)


def test_genesis_can_converge_from_genesis_history_alone():
    # The concrete failure the tag-agnostic baseline avoids: Micro-AI #3 never
    # runs during GENESIS, so a resting floor drawn from idle entries would not
    # exist yet and genesis could never terminate.
    log = log_of([1.0] * 4, tag=StateTag.GENESIS_ITERATION)
    assert check_convergence(0.1, log, k=config.CONVERGENCE_K_GENESIS).low


def test_separate_k_values_exist_for_each_application():
    # §18.1 asks for room for two, even if they end up identical. There were
    # three: §13's regulation k went with the check it scaled, which reported
    # resolution at maximum drift (§18.41).
    for k in (config.CONVERGENCE_K_GENESIS, config.CONVERGENCE_K_SILENCE):
        assert k > 0.0
    assert not hasattr(config, "CONVERGENCE_K_REGULATION")


def test_rejects_a_nonpositive_k_or_window():
    with pytest.raises(ValueError):
        check_convergence(1.0, log_of([1.0]), k=0.0)
    with pytest.raises(ValueError):
        resting_baseline(log_of([1.0]), window=0)


# ── §18.27: a zero delta is not convergence ─────────────────────────────────

def test_a_zero_delta_does_not_converge_against_an_empty_log():
    # `magnitude <= threshold` alone made `0.0 <= 0.0` true, so an instance
    # that had moved by nothing reported convergence on its first comparison.
    reading = check_convergence(0.0, DeltaLog(), 0.5)
    assert reading.baseline == 0.0
    assert not reading.low


def test_a_zero_delta_does_not_converge_against_a_real_baseline():
    # The worse case: with history, a zero magnitude reported the *strongest*
    # convergence available rather than none.
    log = DeltaLog()
    for _ in range(4):
        log.record(delta(1.0), StateTag.GENESIS_ITERATION)

    zero = check_convergence(0.0, log, 0.5)
    assert zero.threshold > 0.0
    assert zero.ratio == 0.0            # reported as measured...
    assert not zero.low           # ...but not treated as settled

    # A genuinely small delta still converges, so the guard has not raised the bar.
    assert check_convergence(1e-3, log, 0.5).low


def test_the_raw_magnitude_series_is_retrievable():
    # Convergence runs on raw; `magnitudes()` was the only series accessor, and
    # the two disagree in shape, not just in scale.
    log = DeltaLog()
    for scale in (1.0, 4.0, 2.0):
        log.record(
            StateDelta(
                raw=np.array([scale, 0.0, 0.0]),
                normalized=np.array([1.0, 0.0, 0.0]),
                magnitude=1.0,
            ),
            StateTag.NORMAL_TURN,
        )

    assert log.raw_magnitudes() == pytest.approx([1.0, 4.0, 2.0])
    assert log.magnitudes() == pytest.approx([1.0, 1.0, 1.0])
    assert len(log.raw_magnitudes()) == len(log)


def test_a_delta_with_no_content_contribution_does_not_converge():
    # §18.27's degenerate state, at the convergence seam. The magnitude is
    # genuinely nonzero and genuinely small relative to the baseline, so every
    # numeric guard passes it. What rules it out is structural.
    log = DeltaLog()
    for _ in range(4):
        log.record(delta(1.0), StateTag.GENESIS_ITERATION)

    numeric_only = check_convergence(1.6487e-09, log, 0.5)
    assert numeric_only.low                    # nothing numeric objects

    structural = check_convergence(1.6487e-09, log, 0.5, content_moved=False)
    assert not structural.low


def test_content_movement_does_not_make_convergence_harder_otherwise():
    # The guard must rule out one specific shape, not raise the bar generally.
    log = DeltaLog()
    for _ in range(4):
        log.record(delta(1.0), StateTag.GENESIS_ITERATION)

    assert check_convergence(0.1, log, 0.5, content_moved=True).low
    assert not check_convergence(5.0, log, 0.5, content_moved=True).low
