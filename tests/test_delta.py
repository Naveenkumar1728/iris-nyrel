import dataclasses

import numpy as np
import pytest

from nyrel.emotion.pad import NEUTRAL, PADCoordinate
from nyrel import config
from nyrel.qc.delta import DeltaMeter, RunningScale, StateDelta, content_moved
from nyrel.substrate.items import Origin
from nyrel.substrate.store import STATE_DIMENSIONS, Substrate


def snapshot_with(main=NEUTRAL):
    """A snapshot carrying an arbitrary main coordinate, built without a store.

    **The named exemption from the substrate range guard, and why it needs no
    hole in production code.** These tests feed the delta meter coordinates from
    1e-6 to 1e6 to prove the running scale normalises each component against its
    own typical movement. That is delta arithmetic over a state vector, not
    substrate content -- the magnitudes are stimulus for a measurement, and no
    instance is claimed to have felt them.

    Routing them through `Substrate.main_emotion` would now be refused, and
    correctly: that setter is one of the five paths where a coordinate stops
    being an intermediate and becomes part of what an instance is.

    So this does not go through the store at all. `DeltaMeter.measure` takes a
    `SubstrateSnapshot`, so the snapshot is what the test needs, and one is
    derived from an empty store's own snapshot with the coordinate replaced.

    **Why production cannot reach this.** It adds no parameter, flag or branch
    to anything under `nyrel/`; the exemption is the absence of a call, not a
    bypass. Nothing in production hand-builds a snapshot -- `Substrate.snapshot`
    is its only producer and it reads the store's own already-guarded
    coordinates -- so there is no path by which this route exists outside this
    file.
    """
    return dataclasses.replace(Substrate().snapshot(), main_emotion=main)


def test_the_first_observation_normalises_to_one_as_a_limit():
    # No branch, no warm-up: the bias correction makes the first observation's
    # scale equal its own magnitude, whatever that magnitude is.
    for size in (1e-6, 1.0, 1e6):
        scale = RunningScale(STATE_DIMENSIONS)
        vector = np.full(STATE_DIMENSIONS, size)
        assert vector / scale.observe(vector) == pytest.approx(
            np.ones(STATE_DIMENSIONS)
        )


def test_scale_converges_on_the_mean_absolute_delta():
    scale = RunningScale(STATE_DIMENSIONS, alpha=0.2)
    for _ in range(200):
        result = scale.observe(np.full(STATE_DIMENSIONS, 3.0))
    assert result == pytest.approx(np.full(STATE_DIMENSIONS, 3.0))


def test_scale_tracks_drift_rather_than_averaging_all_history():
    # Exponential, so an instance whose typical movement changes is measured
    # against what it does now, not against what it used to do.
    scale = RunningScale(STATE_DIMENSIONS, alpha=0.2)
    for _ in range(100):
        scale.observe(np.full(STATE_DIMENSIONS, 1.0))
    for _ in range(100):
        result = scale.observe(np.full(STATE_DIMENSIONS, 10.0))
    assert result == pytest.approx(np.full(STATE_DIMENSIONS, 10.0))


def test_scale_for_does_not_persist_the_observation():
    scale = RunningScale(STATE_DIMENSIONS)
    scale.observe(np.ones(STATE_DIMENSIONS))
    before = scale.count
    scale.scale_for(np.full(STATE_DIMENSIONS, 100.0))
    assert scale.count == before


def test_ceiling_rises_from_one_toward_one_over_alpha():
    scale = RunningScale(STATE_DIMENSIONS, alpha=0.05)
    assert scale.ceiling == pytest.approx(1.0)
    for _ in range(500):
        scale.observe(np.ones(STATE_DIMENSIONS))
    assert scale.ceiling == pytest.approx(20.0, rel=1e-3)


def test_no_component_exceeds_the_ceiling():
    # The bound is structural: an observation is always measured against a scale
    # it has itself contributed to.
    scale = RunningScale(STATE_DIMENSIONS, alpha=0.05)
    for _ in range(50):
        scale.observe(np.ones(STATE_DIMENSIONS))
    ceiling = scale.ceiling
    enormous = np.full(STATE_DIMENSIONS, 1e12)
    assert (enormous / scale.observe(enormous) <= ceiling + 1e-9).all()


def test_identical_states_give_a_zero_delta():
    meter = DeltaMeter()
    state = snapshot_with()
    delta = meter.measure(state, state)
    assert delta.magnitude == 0.0
    assert (delta.raw == 0.0).all()


def test_delta_records_raw_and_normalized_separately():
    meter = DeltaMeter()
    before = snapshot_with(NEUTRAL)
    after = snapshot_with(PADCoordinate(0.5, 0.0, 0.0))
    delta = meter.measure(before, after)

    assert delta.raw.shape == (STATE_DIMENSIONS,)
    assert delta.raw[0] == pytest.approx(0.5)
    # Raw is kept so §18's calibration can re-normalise history later.
    assert not np.array_equal(delta.raw, delta.normalized)


def test_magnitude_scales_with_the_size_of_the_change():
    # Same variance history for both, so the comparison is about the change.
    def magnitude_for(pleasure):
        meter = DeltaMeter()
        for step in (0.1, 0.2, 0.3):
            meter.measure(snapshot_with(), snapshot_with(PADCoordinate(step, 0, 0)))
        return meter.measure(
            snapshot_with(), snapshot_with(PADCoordinate(pleasure, 0, 0))
        ).magnitude

    assert magnitude_for(0.2) < magnitude_for(2.0)


def test_normalisation_uses_each_component_own_typical_movement():
    # A component that habitually moves a lot should register a given absolute
    # change as less significant than one that has been comparatively still.
    meter = DeltaMeter()
    for _ in range(20):
        meter.measure(snapshot_with(), snapshot_with(PADCoordinate(2.0, 0.05, 0.0)))

    delta = meter.measure(
        snapshot_with(), snapshot_with(PADCoordinate(1.0, 1.0, 0.0)), update=False
    )
    assert delta.normalized[0] < delta.normalized[1]


def test_update_false_leaves_the_scale_untouched():
    # Intra-turn probes must not contaminate the running measure of normality.
    meter = DeltaMeter()
    meter.measure(snapshot_with(), snapshot_with(PADCoordinate(0.1, 0, 0)))
    before_count = meter.observation_count

    meter.measure(
        snapshot_with(), snapshot_with(PADCoordinate(9.0, 0, 0)), update=False
    )
    assert meter.observation_count == before_count


def test_a_repeated_excursion_stops_being_surprising():
    meter = DeltaMeter()
    for step in (0.4, 0.6):
        meter.measure(snapshot_with(), snapshot_with(PADCoordinate(step, 0, 0)))

    outlier = (snapshot_with(), snapshot_with(PADCoordinate(5.0, 0, 0)))
    first = meter.measure(*outlier)
    for _ in range(20):
        meter.measure(*outlier)
    settled = meter.measure(*outlier)
    # The first sighting is the surprising one; by the twentieth, an excursion
    # that size is part of what this instance measurably does.
    assert first.magnitude > settled.magnitude


def test_cold_start_no_longer_explodes():
    # Regression on the layer-2 defect: the first delta used to normalise to
    # ~1e12 and poison the resting baseline for a full window.
    meter = DeltaMeter()
    first = meter.measure(snapshot_with(), snapshot_with(PADCoordinate(0.1, 0, 0)))
    assert first.magnitude == pytest.approx(1.0)


@pytest.mark.xfail(
    strict=True,
    reason=("EXPECTED FAILURE, documented (lead's ruling D-TEST, 2026-10-19). It asserts that a perfectly "
            "regular component normalises to 1.0, using component [12] as the self-referentiality MASS. "
            "Commit 9c75e73 (2026-09-05) made [12] the MEAN, which a constant weight never moves after the "
            "first write, so every later raw component is 0 and the magnitude 0.0. The property tested "
            "belongs to a state component that no longer exists. strict=True: if it ever passes, the suite "
            "fails, so the change is seen."),
)
def test_a_perfectly_regular_component_normalises_to_one():
    # Regression on the finding that motivated replacing standard deviation with
    # mean absolute delta: the self-referentiality mass rises by exactly 0.5 per
    # write here, which has zero variance forever and used to be divided by the
    # epsilon guard indefinitely, swamping every other component at ~1e11.
    substrate = Substrate()
    meter = DeltaMeter()
    for _ in range(12):
        before = substrate.snapshot()
        substrate.write("synthetic fixture", NEUTRAL, 0.5, Origin.EAL_MONOLOGUE, 0.2,
                        self_reference=0.41, reaction=PADCoordinate(-0.47, 0.36, -0.08))
        delta = meter.measure(before, substrate.snapshot())
    assert delta.magnitude == pytest.approx(1.0)
    assert delta.normalized[12] == pytest.approx(1.0)  # the mass component


def test_a_monologue_write_alone_produces_a_nonzero_delta():
    # §10's floor: Micro-AI #3 keeps writing at rest, and that has to move the
    # state even when no emotional coordinate changes.
    substrate = Substrate()
    meter = DeltaMeter()
    before = substrate.snapshot()
    substrate.write("synthetic fixture", PADCoordinate(0.2, 0.1, 0.0), 0.9,
                    Origin.EAL_MONOLOGUE, 0.2, self_reference=0.63, reaction=PADCoordinate(0.12, 0.58, -0.33))
    delta = meter.measure(before, substrate.snapshot())
    assert delta.magnitude > 0.0


def test_rejects_a_wrong_width_state():
    meter = DeltaMeter(dimensions=5)
    with pytest.raises(ValueError):
        meter.measure(snapshot_with(), snapshot_with())


# ── §18.40: the structural degeneracy guard ─────────────────────────────────

def test_content_movement_reads_the_signature_components():
    dimensions = STATE_DIMENSIONS
    quiet = np.zeros(dimensions)
    quiet[0] = 0.5                                   # emotion moved, nothing written
    assert not content_moved(quiet)

    wrote = np.zeros(dimensions)
    wrote[-1] = 1e-12                                # any contribution at all
    assert content_moved(wrote)


def test_the_degenerate_delta_is_caught_where_a_magnitude_guard_is_not():
    # The measured degenerate state: a raw magnitude of 1.6487e-09, entirely
    # from the write's own weight arriving in the mass component. It is nonzero,
    # so `magnitude > 0` passes it; it carries no content, so this does not.
    raw = np.zeros(STATE_DIMENSIONS)
    raw[4 * 3] = 1.6487212706195464e-09              # the mass component
    delta = StateDelta(raw=raw, normalized=raw, magnitude=1.0)

    assert delta.raw_magnitude > 0.0                 # a magnitude guard sees nothing
    assert not delta.content_moved                   # this does
