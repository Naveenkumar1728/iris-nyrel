"""The coordinate-to-control-vector map (§12, §17). No model anywhere in these tests.

`nyrel.llm.steering` loads committed arrays and does arithmetic; it imports
numpy and nothing from `llama_cpp`, which is what keeps the stub tier free of a
multi-gigabyte native dependency.
"""

import itertools
import warnings

import numpy as np
import pytest

from nyrel import config
from nyrel.emotion.pad import NEUTRAL, PADCoordinate
from nyrel.llm.backend import Backend
from nyrel.llm.ollama import OllamaBackend
from nyrel.llm.steering import ControlVectors, magnitude


@pytest.fixture(scope="module")
def vectors():
    return ControlVectors()


# ── The map ─────────────────────────────────────────────────────────────────

def test_the_committed_vectors_are_the_shape_the_api_requires(vectors):
    # 35 rows against 36 layers: the API takes n_embd × (n_layer - 1) starting
    # from layer 1. A mismatch is a buffer-size error at the ctypes boundary,
    # so it is checked here and again against the loaded model in the backend.
    assert vectors.rows == 35
    assert vectors.n_embd == 4096
    for axis, array in vectors.directions.items():
        assert array.dtype == np.float32, axis
        assert array.shape == (35, 4096), axis
        # Unit-norm per layer is what makes "strength" mean the per-layer norm,
        # which is the quantity CVEC_S_MAX bounds.
        norms = np.linalg.norm(array, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5), axis


def test_no_coordinate_in_the_cube_can_exceed_the_derived_cap(vectors):
    """Verification (c). The corners are the case per-axis bounds would miss.

    Three axes bounded to ±1 individually still reach √3 together, which is the
    whole reason the cap is on the norm. Swept over a grid that includes every
    corner, every edge midpoint and the origin.
    """
    axis_values = [-1.0, -0.7, -0.3, 0.0, 0.3, 0.7, 1.0]
    worst = 0.0
    for p, a, d in itertools.product(axis_values, repeat=3):
        coordinate = PADCoordinate(p, a, d)
        buffer = vectors.buffer(coordinate)
        if buffer is None:
            assert (p, a, d) == (0.0, 0.0, 0.0)
            continue
        norms = np.linalg.norm(buffer, axis=1)
        worst = max(worst, float(norms.max()))
        assert norms.max() <= config.CVEC_S_MAX + 1e-5, (p, a, d)
    # And the cap is actually reached at a corner rather than being slack.
    corner = vectors.buffer(PADCoordinate(1.0, 1.0, 1.0))
    assert np.allclose(np.linalg.norm(corner, axis=1), config.CVEC_S_MAX, atol=1e-4)
    assert worst == pytest.approx(config.CVEC_S_MAX, abs=1e-4)


def test_strength_is_continuous_and_zero_only_at_the_origin(vectors):
    # Nothing on this path may discretize. Sampled densely along a ray, the
    # applied norm must rise smoothly from exactly zero with no step.
    steps = np.linspace(0.0, 1.0, 201)
    norms = []
    for step in steps:
        coordinate = PADCoordinate(step, step * 0.5, -step * 0.25)
        buffer = vectors.buffer(coordinate)
        norms.append(0.0 if buffer is None
                     else float(np.median(np.linalg.norm(buffer, axis=1))))
    norms = np.array(norms)
    assert norms[0] == 0.0
    assert np.all(np.diff(norms) > 0)                    # strictly increasing
    jumps = np.diff(norms)
    # No step is more than a hair larger than its neighbours: a threshold or a
    # bucket boundary would show up here as one jump far bigger than the rest.
    assert jumps.max() / jumps.min() < 1.05
    assert vectors.buffer(NEUTRAL) is None               # exactly zero, nowhere else


def test_strength_is_proportional_to_the_norm_not_to_any_axis(vectors):
    # §18.64: the buffer norm is the governing quantity. Coordinates of equal
    # magnitude must apply equal strength however that magnitude is distributed.
    same = [PADCoordinate(0.6, 0.0, 0.0), PADCoordinate(0.0, 0.6, 0.0),
            PADCoordinate(0.0, 0.0, 0.6), PADCoordinate(0.3, 0.3, np.sqrt(0.18))]
    strengths = [vectors.strength(c) for c in same]
    assert max(strengths) - min(strengths) < 1e-6
    for coordinate in same:
        assert magnitude(coordinate) == pytest.approx(0.6, abs=1e-6)


def test_an_out_of_range_coordinate_is_refused_not_clamped(vectors):
    # Clamping would leave the cap looking honoured while destroying the
    # evidence that something upstream produced an impossible coordinate.
    with pytest.raises(ValueError, match="outside the readout cube"):
        vectors.buffer(PADCoordinate(1.2, 0.0, 0.0))
    with pytest.raises(ValueError, match="outside the readout cube"):
        vectors.buffer(PADCoordinate(0.0, 0.0, -2.0))


def test_the_buffer_direction_blends_the_axes_rather_than_selecting_one(vectors):
    # A coordinate with three non-zero axes must produce a vector that is none
    # of them — a mapping that picked the largest axis would be a discretization
    # wearing a blend's shape.
    blended = vectors.buffer(PADCoordinate(0.9, 0.4, -0.2))
    for axis, direction in vectors.directions.items():
        cosine = float(np.dot(blended[18], direction[18])
                       / (np.linalg.norm(blended[18]) * np.linalg.norm(direction[18])))
        assert abs(cosine) < 0.99, axis


# ── The backend seam ────────────────────────────────────────────────────────

def test_a_backend_that_cannot_steer_says_so_once_and_loudly():
    # §18.101's failure is a behavioural divergence between backends that
    # nothing anywhere reports. Accepting a coordinate and dropping it silently
    # would be exactly that, so the announcement is at construction.
    with pytest.warns(RuntimeWarning, match="cannot apply PAD control vectors"):
        backend = OllamaBackend()
    assert backend.steers is False

    # Once, not per call: a second generate must not warn again.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert OllamaBackend(announce=False).steers is False


def test_the_protocol_carries_the_coordinate_and_the_capability():
    # `steers` is declared on the protocol as an annotation rather than a class
    # attribute, so it is read off __annotations__ — a Protocol declares shape,
    # and a default here would be a value implementations could inherit by
    # accident instead of stating.
    assert "steers" in Backend.__annotations__
    assert "coordinate" in Backend.generate.__annotations__, (
        "the protocol must carry the coordinate"
    )
    assert "head" in Backend.generate.__annotations__, (
        "the protocol must carry the static head's boundary"
    )

    from nyrel.llm import llamacpp
    # Reachable without importing llama_cpp: the native import is inside the
    # constructor, so the stub tier can read the capability flag.
    assert llamacpp.LlamaCppBackend.steers is True
    assert "llama_cpp" not in __import__("sys").modules


def test_the_reasoner_hands_each_micro_ai_its_own_coordinate():
    # `reply` runs Micro-AI #2 from the applied conversational coordinate and
    # `think` runs #3 from the self-referential one. They are different
    # quantities, which is why the vector is applied per generation rather than
    # installed once on the context.
    from nyrel.llm.turns import TurnReasoner
    from nyrel.runtime.reasoner import Turn

    seen = []

    class Recording:
        steers = True

        def generate_turns(self, turns, temperature, coordinate=None):
            seen.append(coordinate)
            return "Fine."

        def generate_stream(self, lines, temperature, coordinate=None):   # a thought (B1)
            seen.append(coordinate)
            return "Fine."

    reasoner = TurnReasoner(Recording())
    applied = PADCoordinate(0.5, -0.25, 0.75)
    emotion = PADCoordinate(-0.5, 0.25, -0.75)
    reasoner.reply([Turn("hello", hers=False)], applied)
    reasoner.think((), emotion)

    assert seen == [applied, emotion]
    assert seen[0] is not seen[1]


# `test_summarisation_is_not_steered` was here. R1 removed Micro-AI #1, so there is no
# summarisation call to steer or leave unsteered; the test went with the call it tested.
