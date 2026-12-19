import pytest

from nyrel.emotion.pad import NEUTRAL, PADCoordinate
from nyrel.substrate.items import MemoryItem, Origin
from nyrel.substrate.store import Substrate


def add(substrate, self_referentiality, pad=PADCoordinate(0.1, 0.1, 0.1),
        origin=Origin.EAL_CONVERSATIONAL, amplitude=0.2, self_reference=0.43, reaction=PADCoordinate(0.12, 0.58, -0.33)):
    return substrate.write(
        "synthetic fixture content", pad, self_referentiality, origin, amplitude,
        self_reference=self_reference, reaction=reaction,
    )


def test_a_fresh_substrate_is_genuinely_empty():
    # §15: the pattern/cluster store starts empty and personality-defining
    # content is earned. A default-constructed substrate must contain nothing.
    substrate = Substrate()
    assert len(substrate) == 0
    assert substrate.items == ()
    assert substrate.main_emotion == NEUTRAL
    assert substrate.self_referential_emotion == NEUTRAL


def test_writes_are_sequential_and_append_only():
    substrate = Substrate()
    first = add(substrate, 0.2)
    second = add(substrate, 0.8)
    assert (first.sequence, second.sequence) == (0, 1)
    assert substrate.items == (first, second)


def test_item_rejects_out_of_range_self_referentiality():
    with pytest.raises(ValueError):
        MemoryItem("x", NEUTRAL, 1.5, 0.4, None, (), 0.2, Origin.LEAD, 0, 0.0)


def test_view_weights_are_complementary_and_exclude_nothing():
    substrate = Substrate()
    add(substrate, 0.9)
    add(substrate, 0.1)
    add(substrate, 0.0)

    general = substrate.weighted_view(0.0)
    self_referential = substrate.weighted_view(1.0)

    # Every item appears in every view — a view weights, it never filters.
    assert len(general) == len(self_referential) == 3
    for (item, general_weight), (_, self_weight) in zip(general, self_referential):
        assert self_weight == pytest.approx(item.self_referentiality)
        assert general_weight == pytest.approx(1.0 - item.self_referentiality)


def test_intermediate_view_positions_are_legitimate():
    substrate = Substrate()
    add(substrate, 0.9)
    add(substrate, 0.1)
    # At the midpoint every item is equally relevant regardless of its weight.
    assert [w for _, w in substrate.weighted_view(0.5)] == pytest.approx([0.5, 0.5])


def test_view_position_must_be_on_the_wall():
    with pytest.raises(ValueError):
        Substrate().weighted_view(1.5)


def test_recency_weights_decay_by_halflife():
    substrate = Substrate(recency_halflife=2.0)
    for _ in range(5):
        add(substrate, 0.5)
    weights = substrate.recency_weights()
    assert weights[-1] == pytest.approx(1.0)          # newest
    assert weights[-3] == pytest.approx(0.5)          # one halflife back
    assert weights[-5] == pytest.approx(0.25)         # two halflives back


def test_centroid_follows_the_view_position():
    substrate = Substrate()
    add(substrate, 1.0, pad=PADCoordinate(1.0, 0.0, 0.0))
    add(substrate, 0.0, pad=PADCoordinate(-1.0, 0.0, 0.0))

    assert substrate.centroid(1.0).pleasure == pytest.approx(1.0)
    assert substrate.centroid(0.0).pleasure == pytest.approx(-1.0)


def test_centroid_of_an_empty_store_is_neutral():
    assert Substrate().centroid(0.5) == NEUTRAL


def test_snapshot_is_twenty_two_raw_dimensions():
    # 21 before B3 (2026-10-02), which added the newness total at index 13.
    substrate = Substrate()
    substrate.main_emotion = PADCoordinate(0.2, 0.3, 0.4)
    add(substrate, 0.75)

    snapshot = substrate.snapshot()
    assert snapshot.to_array().shape == (22,)
    assert snapshot.self_referentiality_mass == pytest.approx(0.75)
    # Raw, not variance-normalised — normalisation is the QC layer's job.
    assert snapshot.main_emotion == PADCoordinate(0.2, 0.3, 0.4)


def test_snapshot_carries_no_content_blind_component():
    # A bare item count was deliberately excluded: a fixed per-write increment
    # would make part of §10's delta evidence of bookkeeping rather than of
    # experience. Two writes with identical content and weight must therefore
    # leave the state vector unmoved.
    substrate = Substrate()
    add(substrate, 0.0, pad=NEUTRAL)
    before = substrate.snapshot().to_array()
    add(substrate, 0.0, pad=NEUTRAL)
    after = substrate.snapshot().to_array()
    assert (before == after).all()


def test_a_monologue_write_moves_state_even_with_emotion_unchanged():
    # §10's delta floor depends on this: Micro-AI #3 keeps writing at rest, and
    # those writes must move the state vector even when no PAD coordinate does.
    substrate = Substrate()
    before = substrate.snapshot().to_array()
    add(substrate, 0.9, origin=Origin.EAL_MONOLOGUE)
    after = substrate.snapshot().to_array()
    assert not (before == after).all()


def test_append_existing_rejects_a_sequence_gap():
    substrate = Substrate()
    with pytest.raises(ValueError):
        substrate.append_existing(
            MemoryItem("x", NEUTRAL, 0.5, 0.4, PADCoordinate(0.2, 0.1, -0.3), (), 0.2, Origin.LEAD,
                       sequence=7, timestamp=0.0)
        )


# ── the substrate range boundary ────────────────────────────────────────────
# Five paths carry a coordinate into the store. Each is tested separately: a
# guard on four of five would pass any test that only exercised those four, and
# the two disk-restore paths are exactly the ones a turn-driven test never
# touches.

OUT_OF_RANGE = PADCoordinate(1.5, 0.0, 0.0)


def test_the_constructor_refuses_an_out_of_range_coordinate():
    with pytest.raises(ValueError, match="outside the PAD range"):
        Substrate(main_emotion=OUT_OF_RANGE)
    with pytest.raises(ValueError, match="outside the PAD range"):
        Substrate(self_referential_emotion=OUT_OF_RANGE)


def test_the_main_emotion_setter_refuses_an_out_of_range_coordinate():
    substrate = Substrate()
    with pytest.raises(ValueError, match="outside the PAD range"):
        substrate.main_emotion = OUT_OF_RANGE


def test_the_self_referential_setter_refuses_an_out_of_range_coordinate():
    substrate = Substrate()
    with pytest.raises(ValueError, match="outside the PAD range"):
        substrate.self_referential_emotion = OUT_OF_RANGE


def test_write_refuses_an_out_of_range_coordinate():
    substrate = Substrate()
    with pytest.raises(ValueError, match="outside the PAD range"):
        substrate.write("something", OUT_OF_RANGE, 0.5, Origin.EAL_CONVERSATIONAL, 0.4,
                        self_reference=0.4, reaction=None)


def test_append_existing_refuses_an_out_of_range_coordinate():
    """The load-from-disk path, which no turn-driven test reaches.

    A store written before this guard existed, or corrupted since, must be
    refused rather than trusted because it is already on disk.
    """
    substrate = Substrate()
    item = MemoryItem(
        content="restored",
        pad=OUT_OF_RANGE,
        self_referentiality=0.5,
        self_reference=0.4, reaction=PADCoordinate(-0.26, -0.41, 0.52),
        content_vector=(),
        origin=Origin.EAL_CONVERSATIONAL,
        amplitude=0.4,
        sequence=0,
        timestamp=1.0,
    )
    with pytest.raises(ValueError, match="outside the PAD range"):
        substrate.append_existing(item)


def test_the_bounds_themselves_are_accepted_at_the_boundary():
    # parse_emission accepts exactly +/-1.0, so the store must too or a legal
    # emission would be refused one step later.
    substrate = Substrate(main_emotion=PADCoordinate(-1.0, 1.0, 0.0))
    substrate.self_referential_emotion = PADCoordinate(1.0, -1.0, 1.0)
    item = substrate.write(
        "at the edge", PADCoordinate(1.0, 1.0, -1.0), 0.5,
        Origin.EAL_CONVERSATIONAL, 0.4, self_reference=0.4, reaction=PADCoordinate(0.31, -0.22, 0.14),
    )
    assert item.pad == PADCoordinate(1.0, 1.0, -1.0)


def test_an_out_of_range_coordinate_is_refused_not_clamped():
    """Refusal, not repair.

    Clamping is the hard boundary this project forbids, and it would also hide
    the defect: a coordinate folded to the limit is indistinguishable from one
    that legitimately arrived there. So the store must be left untouched by a
    rejected write rather than holding a repaired value.
    """
    substrate = Substrate()
    before = substrate.main_emotion
    with pytest.raises(ValueError):
        substrate.main_emotion = PADCoordinate(4.0, 0.0, 0.0)
    assert substrate.main_emotion == before
    with pytest.raises(ValueError):
        substrate.write("x", PADCoordinate(4.0, 0.0, 0.0), 0.5,
                        Origin.EAL_CONVERSATIONAL, 0.4, self_reference=0.4, reaction=None)
    assert len(substrate) == 0
