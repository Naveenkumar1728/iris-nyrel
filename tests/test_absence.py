"""R6/R8 in the ESVC space: an absent quantity is masked, never filled in.

Loudness is absent for her thoughts and replies (R8); self-reference is absent when there is no
memory to measure it against (R6). Absent is carried as NaN through the situational block and
every comparison uses only the components BOTH vectors have. Filling a default (0.0, or a mean)
would be a claim — silence, or "not about her" — that nothing measured.
"""

import math

import numpy as np
import pytest

from nyrel.eal.clustering import ClusterSpace, block_cosine_distance, cosine_distance
from nyrel.eal.encoding import ESVCEncoder, HashingContentEncoder
from nyrel.emotion.pad import PADCoordinate

PAD = PADCoordinate(0.21, -0.34, 0.12)
SITUATIONAL = 5


REACTION = 3
READ = PADCoordinate(0.41, -0.17, 0.29)       # a read reaction: arbitrary, explicit


def encoder():
    return ESVCEncoder(content_encoder=HashingContentEncoder(dimensions=64))


def test_absent_loudness_is_carried_as_absent_not_zero():
    vector = encoder().encode("a thought", PAD, None, 0.37, READ)
    situational = vector[-(SITUATIONAL + REACTION):-REACTION]
    assert math.isnan(situational[3])
    assert np.all(np.isfinite(situational[[0, 1, 2, 4]]))
    assert np.linalg.norm(situational[[0, 1, 2, 4]]) == pytest.approx(1.0, abs=1e-6)


def test_absent_self_reference_is_carried_as_absent():
    vector = encoder().encode("a sentence", PAD, 0.06, None, READ)
    assert math.isnan(vector[-REACTION - 1])


def test_an_absent_quantity_does_not_move_its_own_scale():
    """A thought has no loudness, so it must not teach the loudness scale anything."""
    e = encoder()
    e.encode("heard", PAD, 0.06, 0.4, READ)
    before = e._scales[3].count
    e.encode("thought", PAD, None, 0.4, READ)
    assert e._scales[3].count == before
    assert e._scales[4].count == before + 1


def test_distance_uses_only_what_both_vectors_have():
    heard = np.array([1.0, 0.0, 0.3, 0.5])
    thought = np.array([1.0, 0.0, 0.3, np.nan])
    assert cosine_distance(heard, thought) == pytest.approx(0.0, abs=1e-12)
    other = np.array([0.0, 1.0, 0.3, np.nan])
    expected = 1.0 - (0.09) / (np.linalg.norm([1.0, 0.0, 0.3]) * np.linalg.norm([0.0, 1.0, 0.3]))
    assert cosine_distance(heard, other) == pytest.approx(expected)


def test_the_same_moment_heard_or_thought_is_the_same_point():
    """Identical content and emotion must not read as different merely because one has a
    loudness and the other has none. Plain masked cosine fails this — the encoder normalised
    each situational block over what it had — so ESVC comparison re-normalises the situational
    block over the SHARED components (`block_cosine_distance`). Scales held fixed
    (update=False) so only the absence differs."""
    e = encoder()
    e.encode("the kettle is on", PAD, 0.06, 0.4, READ)                    # give the scales history
    heard = e.encode("the kettle is on", PAD, 0.06, 0.4, READ, update=False)
    thought = e.encode("the kettle is on", PAD, None, 0.4, READ, update=False)
    assert block_cosine_distance(heard, thought, SITUATIONAL, REACTION) == pytest.approx(0.0, abs=1e-9)
    assert cosine_distance(heard, thought) > 1e-6, "masking alone was enough; the fix is untested"


def test_the_cluster_space_refits_and_matches_with_absent_components():
    e = encoder()
    space = ClusterSpace(eps=0.35, min_samples=2, situational=SITUATIONAL, reaction=REACTION)
    texts = ["the rain on the window", "the rain on the window again", "rain on the window",
             "a train leaves at noon"]
    for i, text in enumerate(texts):
        amplitude = 0.05 if i % 2 == 0 else None
        space.add(e.encode(text, PAD, amplitude, 0.3 + 0.1 * i, READ if i % 3 else None), PAD,
                  item_id=i, sample_weight=0.8)
    space.refit()
    cluster, distance = space.nearest(e.encode("rain on the window", PAD, None, None, None, update=False))
    assert cluster is not None and math.isfinite(distance)
    assert all(np.all(np.isfinite(c.centroid[:-SITUATIONAL])) for c in space.clusters)
