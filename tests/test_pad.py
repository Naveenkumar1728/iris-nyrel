import math

import numpy as np
import pytest

from nyrel import config
from nyrel.emotion.pad import (
    NEUTRAL,
    PADCoordinate,
    saturate,
    validate_axis_bounds,
    weighted_mean,
)


def test_distance_is_euclidean_not_cosine():
    # Same direction, different magnitude. Cosine distance would call these
    # identical; Euclidean must not, because magnitude is emotional intensity
    # and §13's reward ceilings bound exactly that.
    mild = PADCoordinate(0.1, 0.1, 0.1)
    intense = PADCoordinate(0.9, 0.9, 0.9)
    assert mild.distance_to(intense) == pytest.approx(math.sqrt(3) * 0.8)
    assert mild.intensity() < intense.intensity()


def test_distance_is_symmetric_and_zero_on_self():
    a = PADCoordinate(0.4, -0.2, 0.7)
    b = PADCoordinate(-0.1, 0.5, 0.0)
    assert a.distance_to(b) == pytest.approx(b.distance_to(a))
    assert a.distance_to(a) == 0.0


def test_intensity_measures_from_neutral():
    assert NEUTRAL.intensity() == 0.0
    assert PADCoordinate(0.0, -0.5, 0.0).intensity() == pytest.approx(0.5)


def test_blend_is_convex_and_continuous():
    a = PADCoordinate(-1.0, -1.0, -1.0)
    b = PADCoordinate(1.0, 1.0, 1.0)

    assert a.blend(b, 0.0) == a
    assert a.blend(b, 1.0) == b
    assert a.blend(b, 0.5) == PADCoordinate(0.0, 0.0, 0.0)

    # A blend of two in-range coordinates cannot escape the range, at any weight.
    for weight in np.linspace(0.0, 1.0, 21):
        blended = a.blend(b, float(weight))
        assert all(-1.0 <= axis <= 1.0 for axis in blended.to_array())


def test_blend_moves_monotonically_with_weight():
    a = PADCoordinate(0.0, 0.0, 0.0)
    b = PADCoordinate(1.0, 0.0, 0.0)
    distances = [a.distance_to(a.blend(b, w)) for w in np.linspace(0.0, 1.0, 11)]
    assert distances == sorted(distances)


def test_weighted_mean_of_empty_store_is_neutral():
    # The continuous limit as weight mass vanishes, not a special-cased branch.
    assert weighted_mean([], []) == NEUTRAL
    assert weighted_mean([PADCoordinate(0.5, 0.5, 0.5)], [0.0]) == NEUTRAL


def test_weighted_mean_weights_by_magnitude():
    a = PADCoordinate(0.0, 0.0, 0.0)
    b = PADCoordinate(1.0, 1.0, 1.0)
    assert weighted_mean([a, b], [3.0, 1.0]) == PADCoordinate(0.25, 0.25, 0.25)


def test_weighted_mean_rejects_mismatched_or_negative_weights():
    coordinates = [PADCoordinate(0.0, 0.0, 0.0), PADCoordinate(1.0, 1.0, 1.0)]
    with pytest.raises(ValueError):
        weighted_mean(coordinates, [1.0])
    with pytest.raises(ValueError):
        weighted_mean(coordinates, [1.0, -1.0])


def test_array_roundtrip_and_shape_validation():
    coordinate = PADCoordinate(0.3, -0.4, 0.9)
    assert PADCoordinate.from_array(coordinate.to_array()) == coordinate
    with pytest.raises(ValueError):
        PADCoordinate.from_array([0.1, 0.2])


def test_coordinates_are_immutable():
    coordinate = PADCoordinate(0.1, 0.2, 0.3)
    with pytest.raises(AttributeError):
        coordinate.pleasure = 0.9


def test_module_exposes_no_cosine_helper():
    # Guards the deliberate omission described in the pad module docstring:
    # cosine belongs to the high-dimensional ESVC vectors, never to PAD space.
    import nyrel.emotion.pad as pad_module

    assert not [name for name in dir(pad_module) if "cosine" in name.lower()]


def test_saturation_never_reaches_the_bound():
    # A clamp would collapse everything past the limit onto one point; §13's
    # intensity ceilings need "very intense" and "more intense still" to stay
    # distinguishable.
    from nyrel.emotion.pad import saturate

    previous = 0.0
    for raw in (1.0, 2.0, 10.0, 50.0, 70.0):
        value = saturate(PADCoordinate(raw, 0.0, 0.0)).pleasure
        assert value < 1.0
        assert value > previous  # still strictly ordered out at the extremes
        previous = value


def test_saturation_asymptote_is_float_limited_and_the_limit_is_pinned():
    # Honest boundary of the never-reaches property: exact in real arithmetic,
    # but past ~78x the bound at the default sharpness the deviation underflows
    # and coordinates round to exactly 1.0. Pinned so a change in the constant
    # that moves this crossover is deliberate rather than silent.
    from nyrel.emotion.pad import saturate

    assert saturate(PADCoordinate(78.0, 0, 0)).pleasure < 1.0
    assert saturate(PADCoordinate(200.0, 0, 0)).pleasure == 1.0
    # Softening the bend buys tail range back, at the cost of interior fidelity.
    assert saturate(PADCoordinate(200.0, 0, 0), sharpness=4.0).pleasure < 1.0


def test_saturation_is_near_identity_through_the_interior():
    from nyrel.emotion.pad import saturate

    assert saturate(PADCoordinate(0.5, 0, 0)).pleasure == pytest.approx(0.5, rel=1e-3)
    assert saturate(PADCoordinate(0.9, 0, 0)).pleasure == pytest.approx(0.9, rel=0.05)
    assert saturate(NEUTRAL) == NEUTRAL


def test_saturation_is_odd_symmetric_and_monotonic():
    from nyrel.emotion.pad import saturate

    for raw in (0.25, 0.75, 1.5, 4.0):
        assert saturate(PADCoordinate(-raw, 0, 0)).pleasure == pytest.approx(
            -saturate(PADCoordinate(raw, 0, 0)).pleasure
        )

    values = [saturate(PADCoordinate(x, 0, 0)).pleasure for x in np.linspace(-5, 5, 101)]
    assert values == sorted(values)


def test_saturation_applies_per_axis_independently():
    from nyrel.emotion.pad import saturate

    saturated = saturate(PADCoordinate(5.0, 0.3, -5.0))
    assert saturated.pleasure < 1.0
    assert saturated.arousal == pytest.approx(0.3, rel=1e-3)
    assert saturated.dominance > -1.0


def test_saturation_is_not_idempotent_and_is_documented_as_such():
    # Guards the "apply once, where a coordinate is produced" rule: if this ever
    # became idempotent the docstring would be wrong, and if it is applied twice
    # by accident the compression compounds.
    from nyrel.emotion.pad import saturate

    once = saturate(PADCoordinate(1.5, 0, 0))
    twice = saturate(once)
    assert twice.pleasure < once.pleasure


def test_saturation_rejects_nonpositive_parameters():
    from nyrel.emotion.pad import saturate

    with pytest.raises(ValueError):
        saturate(PADCoordinate(1.0, 0, 0), bound=0.0)
    with pytest.raises(ValueError):
        saturate(PADCoordinate(1.0, 0, 0), sharpness=0.0)


def test_asymmetric_pad_bounds_fail_loudly_rather_than_silently():
    # `PAD_AXIS_MIN` had no consumer, so an edit to the lower bound would have
    # changed the documented coordinate system and nothing else — the saturating
    # map is symmetric in a single bound and would have ignored it.
    original = config.PAD_AXIS_MIN
    try:
        config.PAD_AXIS_MIN = -0.5
        with pytest.raises(ValueError, match="asymmetric"):
            validate_axis_bounds()
    finally:
        config.PAD_AXIS_MIN = original

    validate_axis_bounds()                       # symmetric config passes


def test_the_bounds_check_is_not_in_the_hot_path():
    # It was, for one round. A guard that can fire mid-run on config an
    # instance started up with is a trap rather than a guard, so `saturate`
    # must not consult `PAD_AXIS_MIN` at all — the check happens at import.
    original = config.PAD_AXIS_MIN
    try:
        config.PAD_AXIS_MIN = -0.5               # asymmetric, and irrelevant here
        assert saturate(PADCoordinate(2.0, 0.0, 0.0)).pleasure < config.PAD_AXIS_MAX
    finally:
        config.PAD_AXIS_MIN = original
