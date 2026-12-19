import math

import numpy as np
import pytest

from nyrel.eal.access_tree import AccessTree
from nyrel.eal.clustering import Cluster, ClusterSpace, cosine_distance
from nyrel.eal.encoding import TOKEN_PATTERN, ESVCEncoder, HashingContentEncoder
from nyrel.eal.instance import EALInstance
from nyrel.eal.matching import match, novelty_emotion
from nyrel.emotion.pad import NEUTRAL, PADCoordinate
from nyrel.substrate.items import Origin
from nyrel.substrate.store import Substrate


# ── Encoding ────────────────────────────────────────────────────────────────

def test_hashing_is_stateless_so_early_vectors_stay_comparable():
    # The property TF-IDF could not offer: nothing about the mapping depends on
    # what has been encoded before it.
    first = HashingContentEncoder(256)
    second = HashingContentEncoder(256)
    for _ in range(50):
        second.encode("unrelated intervening text")
    assert first.encode("a situation") == pytest.approx(second.encode("a situation"))


def test_both_blocks_arrive_unit_norm_so_neither_dominates():
    encoder = ESVCEncoder(HashingContentEncoder(64))
    vector = encoder.encode("some content", PADCoordinate(0.4, 0.1, -0.2), 0.3, 0.6,
                            PADCoordinate(-0.8, 0.3, 1.2))
    content, situational, reaction = vector[:64], vector[64:69], vector[69:]
    assert np.linalg.norm(content) == pytest.approx(1.0)
    assert np.linalg.norm(situational) == pytest.approx(1.0, rel=1e-6)
    assert np.linalg.norm(reaction) == pytest.approx(1.0, rel=1e-6)      # D1(b): a third block


def test_an_item_and_a_live_situation_encode_identically():
    # The situation-versus-item problem resolves by construction: same path,
    # same space, no conversion step.
    encoder = ESVCEncoder(HashingContentEncoder(64))
    substrate = Substrate()
    item = substrate.write("hello there", PADCoordinate(0.2, 0.3, 0.4), 0.5,
                           Origin.LEAD, 0.7, self_reference=0.35,
                           reaction=PADCoordinate(0.6, -0.4, 0.2))

    as_item = encoder.encode_item(item, update=False)
    as_situation = encoder.encode("hello there", PADCoordinate(0.2, 0.3, 0.4), 0.7,
                                  0.5, PADCoordinate(0.6, -0.4, 0.2), update=False)
    assert as_item == pytest.approx(as_situation)


def test_query_encoding_does_not_move_the_measured_scales():
    encoder = ESVCEncoder(HashingContentEncoder(64))
    read = PADCoordinate(-0.3, 0.7, 0.1)
    encoder.encode("stored", PADCoordinate(0.1, 0.1, 0.1), 0.2, 0.3, read, update=True)
    baseline = encoder.encode("probe", PADCoordinate(0.5, 0.5, 0.5), 0.9, 0.9, read,
                              update=False)
    for _ in range(10):
        encoder.encode("probe", PADCoordinate(0.5, 0.5, 0.5), 0.9, 0.9, read, update=False)
    after = encoder.encode("probe", PADCoordinate(0.5, 0.5, 0.5), 0.9, 0.9, read,
                           update=False)
    assert baseline == pytest.approx(after)


def test_matching_is_lexical_and_that_limit_is_visible():
    # §18.15, pinned rather than left as folklore: same meaning, different
    # words, no match.
    encoder = HashingContentEncoder(512)
    same_words = cosine_distance(encoder.encode("i am tired"),
                                 encoder.encode("i am tired"))
    paraphrase = cosine_distance(encoder.encode("i am tired"),
                                 encoder.encode("exhaustion has set in"))
    assert same_words == pytest.approx(0.0)
    assert paraphrase == pytest.approx(1.0)


# ── Clustering ──────────────────────────────────────────────────────────────

def unit(*values):
    vector = np.array(values, dtype=float)
    return vector / np.linalg.norm(vector)


def add(space, vector, pad=NEUTRAL, sample_weight=1.0):
    """Add a point with a fresh item id, standing in for a substrate sequence."""
    return space.add(vector, pad, item_id=len(space), sample_weight=sample_weight)


def test_a_fresh_space_has_no_clusters():
    space = ClusterSpace()
    assert space.clusters == ()
    assert len(space) == 0


def test_refit_fires_exactly_when_pending_reaches_min_samples():
    # The cadence is a consequence of min_samples, not a separate constant:
    # below it DBSCAN could not form a cluster from the pending points anyway.
    space = ClusterSpace(eps=0.2, min_samples=3)
    for _ in range(2):
        add(space, unit(1.0, 0.0, 0.0), NEUTRAL)
        assert space.refit_count == 0
    add(space, unit(1.0, 0.0, 0.0), NEUTRAL)
    assert space.refit_count == 1
    assert len(space.clusters) == 1


def test_points_that_fit_an_existing_cluster_do_not_force_a_refit():
    space = ClusterSpace(eps=0.2, min_samples=3)
    for _ in range(3):
        add(space, unit(1.0, 0.0, 0.0), NEUTRAL)
    refits = space.refit_count

    for _ in range(10):
        add(space, unit(1.0, 0.01, 0.0), NEUTRAL)
    assert space.refit_count == refits          # nothing new to discover
    assert space.pending == ()
    assert len(space.clusters[0]) == 13




def test_sample_weight_influences_core_formation():
    # §7's permeable wall reaching the clustering layer: a view weights points
    # rather than excluding them.
    heavy = ClusterSpace(eps=0.2, min_samples=3)
    light = ClusterSpace(eps=0.2, min_samples=3)
    for _ in range(3):
        add(heavy, unit(1.0, 0.0, 0.0), NEUTRAL, sample_weight=1.0)
        add(light, unit(1.0, 0.0, 0.0), NEUTRAL, sample_weight=0.1)
    assert len(heavy.clusters) == 1
    assert len(light.clusters) == 0     # too little weight to form a core


def test_cluster_emotion_is_a_pad_mean_not_a_vector_mean():
    # The metric split in practice: ESVC space is cosine, emotion stays PAD.
    space = ClusterSpace(eps=0.5, min_samples=2)
    add(space, unit(1.0, 0.0, 0.0), PADCoordinate(1.0, 0.0, 0.0))
    add(space, unit(1.0, 0.1, 0.0), PADCoordinate(0.0, 0.0, 0.0))
    assert space.clusters[0].emotion.pleasure == pytest.approx(0.5)


def test_a_cluster_carries_no_standing_of_its_own():
    # Removed rather than left unread: a monotone per-cluster counter is exactly
    # what gets wired into something later because it happens to be there. A
    # pattern's track record lives on its member items, via the signed ledger
    # that §8's trust radius reads. DBSCAN's sample_weight is a different
    # quantity and stays.
    space = ClusterSpace(eps=0.2, min_samples=2)
    for _ in range(3):
        add(space, unit(1.0, 0.0, 0.0), NEUTRAL)
    assert not hasattr(space.clusters[0], "weight")


def test_cosine_distance_treats_a_zero_vector_as_maximally_distant():
    assert cosine_distance(np.zeros(3), unit(1.0, 0.0, 0.0)) == 1.0


# ── Access tree ─────────────────────────────────────────────────────────────

def test_tree_is_empty_with_no_clusters_and_a_leaf_with_one():
    assert AccessTree.build([]).root is None
    assert AccessTree.build([]).descend(unit(1.0, 0.0, 0.0)) is None

    single = Cluster(identifier=0, member_indices={0}, centroid=unit(1.0, 0.0, 0.0))
    tree = AccessTree.build([single])
    assert tree.root.is_leaf
    assert tree.descend(unit(1.0, 0.0, 0.0)) is single


def test_tree_is_built_from_discovered_clusters_only():
    # No Core/Social/Self-aware scaffolding: leaf count equals cluster count,
    # and the structure comes from the data.
    clusters = [
        Cluster(identifier=i, member_indices={i}, centroid=unit(*c))
        for i, c in enumerate([(1, 0, 0), (0.99, 0.1, 0), (0, 1, 0), (0, 0, 1)])
    ]
    tree = AccessTree.build(clusters)
    assert len(tree) == 4
    assert tree.descend(unit(0.0, 0.0, 1.0)) is clusters[3]


# ── Matching and the applied blend ──────────────────────────────────────────

def test_confidence_is_zero_at_no_clusters_as_a_limit():
    # exp(-inf) evaluates to 0.0; there is no `if n == 0` in the path.
    found = match(ClusterSpace(), unit(1.0, 0.0, 0.0))
    assert found.cluster is None
    assert found.distance == math.inf
    assert found.confidence == 0.0


def test_confidence_falls_off_continuously_with_distance():
    space = ClusterSpace(eps=0.5, min_samples=1)
    add(space, unit(1.0, 0.0, 0.0), NEUTRAL)

    exact = match(space, unit(1.0, 0.0, 0.0)).confidence
    near = match(space, unit(1.0, 0.3, 0.0)).confidence
    far = match(space, unit(0.0, 1.0, 0.0)).confidence
    assert exact == pytest.approx(1.0)
    assert 0.0 < far < near < exact


def test_novelty_touches_arousal_only():
    current = PADCoordinate(0.3, 0.1, -0.4)
    novel = novelty_emotion(current, confidence=0.0, gain=0.5)
    assert novel.pleasure == current.pleasure        # never authored
    assert novel.dominance == current.dominance      # never authored
    assert novel.arousal == pytest.approx(0.6)


def test_novelty_arousal_habituates_with_confidence():
    current = PADCoordinate(0.0, 0.0, 0.0)
    unfamiliar = novelty_emotion(current, confidence=0.0, gain=0.5).arousal
    half = novelty_emotion(current, confidence=0.5, gain=0.5).arousal
    familiar = novelty_emotion(current, confidence=1.0, gain=0.5).arousal
    assert unfamiliar == pytest.approx(0.5)
    assert half == pytest.approx(0.25)
    assert familiar == pytest.approx(0.0)


def test_an_empty_instance_applies_pure_novelty():
    instance = EALInstance(view_position=0.0)
    applied = instance.decide("anything at all", PADCoordinate(0.2, 0.1, 0.3), 0.4, 0.5,
        reaction=None, variation=None)
    assert applied.confidence == 0.0
    assert applied.pad.arousal > 0.1                 # arousal raised
    assert applied.pad.pleasure == pytest.approx(0.2, rel=1e-3)


def test_the_blend_has_no_known_novel_boundary():
    # A half-familiar situation produces a half-novel emotion; nothing snaps.
    instance = EALInstance(view_position=0.0, eps=0.5, min_samples=2)
    substrate = Substrate()
    for _ in range(4):
        substrate.write("the same recurring situation", PADCoordinate(0.8, -0.5, 0.0),
                        0.2, Origin.EAL_CONVERSATIONAL, 0.3, self_reference=0.27, reaction=PADCoordinate(-0.26, -0.41, 0.52))
    instance.ingest(substrate)

    exact = instance.decide("the same recurring situation", NEUTRAL, 0.3, 0.2,
        reaction=None, variation=None)
    other = instance.decide("a completely different set of words", NEUTRAL, 0.3, 0.2,
        reaction=None, variation=None)

    assert exact.confidence > other.confidence
    # Higher confidence pulls the result toward the remembered emotion.
    assert exact.pad.pleasure > other.pad.pleasure
    assert exact.pad.arousal < other.pad.arousal     # less novelty arousal



def test_saturation_engages_when_novelty_pushes_past_the_range():
    # The case the saturating map was built for: a novelty arousal increase on
    # top of an already-high coordinate.
    instance = EALInstance(view_position=0.0, novelty_gain=0.5)
    applied = instance.decide("unfamiliar", PADCoordinate(0.0, 0.95, 0.0), 0.3, 0.5,
        reaction=None, variation=None)
    raw = 0.95 + 0.5           # what an unsaturated blend would have produced
    assert raw > 1.0
    assert applied.pad.arousal < 1.0
    assert applied.pad.arousal < raw


def test_instances_are_independent_with_their_own_cluster_spaces():
    # §8: Micro-AI #2 and #3 hold separate instances over different views of one
    # store. The "threeness" is here, not in model weights.
    substrate = Substrate()
    substrate.write("conversational content", PADCoordinate(0.3, 0.0, 0.0), 0.05,
                    Origin.EAL_CONVERSATIONAL, 0.3, self_reference=0.12, reaction=PADCoordinate(0.31, -0.22, 0.14))
    substrate.write("monologue content", PADCoordinate(-0.3, 0.0, 0.0), 0.95,
                    Origin.EAL_MONOLOGUE, 0.1, self_reference=0.81, reaction=None)

    general = EALInstance(view_position=0.0)
    self_referential = EALInstance(view_position=1.0)
    general.ingest(substrate)
    self_referential.ingest(substrate)

    assert general.space is not self_referential.space
    # Both saw every item — a view weights, it never filters.
    assert len(general.space) == len(self_referential.space) == 2
    items = substrate.items
    assert general.view_weight(items[0]) > general.view_weight(items[1])
    assert self_referential.view_weight(items[1]) > self_referential.view_weight(items[0])


def test_view_position_must_be_on_the_wall():
    with pytest.raises(ValueError):
        EALInstance(view_position=1.5)


def four_cluster_space():
    space = ClusterSpace(eps=0.3, min_samples=2)
    for region in [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]:
        for _ in range(2):
            add(space, unit(*region), NEUTRAL)
    assert len(space.clusters) == 4
    return space


def test_descend_agrees_with_exhaustive_nearest_when_the_answer_is_unambiguous():
    space = four_cluster_space()
    tree = AccessTree.build(list(space.clusters))
    for cluster in space.clusters:
        query = cluster.centroid + 0.01
        exhaustive, _ = space.nearest(query)
        assert tree.descend(query) is exhaustive


def test_descend_is_approximate_and_that_is_pinned_not_assumed():
    # CHARACTERISATION. Greedy descent compares a query against *averaged*
    # subtree centroids, which is a weak signal: the mean of two well-separated
    # centroids sits near neither. Measured over uniformly random queries it
    # disagrees with exhaustive nearest on roughly a fifth of them, and not only
    # at boundaries — the excess distance taken reaches nearly half the cosine
    # range. This is why matching uses exhaustive search, and why switching to
    # the tree would be a behaviour change rather than an optimisation.
    space = four_cluster_space()
    tree = AccessTree.build(list(space.clusters))

    rng = np.random.default_rng(20260818)
    disagreements = 0
    for _ in range(400):
        query = unit(*rng.random(4))
        exhaustive, _ = space.nearest(query)
        if tree.descend(query) is not exhaustive:
            disagreements += 1
    assert 0.10 < disagreements / 400 < 0.30


def test_contributions_key_to_item_ids_and_sum_to_one():
    space = ClusterSpace(eps=0.4, min_samples=2)
    for _ in range(3):
        add(space, unit(1.0, 0.0, 0.0), NEUTRAL)
    contributions = space.contributions(space.clusters[0])

    assert {item_id for item_id, _ in contributions} == {0, 1, 2}
    assert sum(share for _, share in contributions) == pytest.approx(1.0)


def test_contribution_share_follows_proximity_and_view_weight():
    space = ClusterSpace(eps=0.6, min_samples=2)
    add(space, unit(1.0, 0.0, 0.0), NEUTRAL, sample_weight=1.0)   # central, heavy
    add(space, unit(1.0, 0.0, 0.0), NEUTRAL, sample_weight=1.0)
    add(space, unit(0.6, 0.8, 0.0), NEUTRAL, sample_weight=0.2)   # far, light
    shares = dict(space.contributions(space.clusters[0]))
    assert shares[0] > shares[2]


def test_ingest_is_a_union_so_repeating_it_cannot_double_count():
    instance = EALInstance(view_position=0.0, eps=0.5, min_samples=2)
    substrate = Substrate()
    for _ in range(3):
        substrate.write("a recurring situation", PADCoordinate(0.5, 0.0, 0.0), 0.2,
                        Origin.EAL_CONVERSATIONAL, 0.3, self_reference=0.29, reaction=PADCoordinate(-0.47, 0.36, -0.08))

    instance.ingest(substrate)
    after_first = len(instance.space)
    instance.ingest(substrate)
    instance.ingest(substrate)
    assert len(instance.space) == after_first == 3

    substrate.write("something new", PADCoordinate(0.1, 0.0, 0.0), 0.2,
                    Origin.EAL_CONVERSATIONAL, 0.3, self_reference=None, reaction=PADCoordinate(0.12, 0.58, -0.33))
    instance.ingest(substrate)
    assert len(instance.space) == 4      # only the new item was added


def test_a_decision_carries_credit_keyed_to_item_ids():
    instance = EALInstance(view_position=0.0, eps=0.5, min_samples=2)
    substrate = Substrate()
    for _ in range(3):
        substrate.write("a recurring situation", PADCoordinate(0.5, 0.0, 0.0), 0.2,
                        Origin.EAL_CONVERSATIONAL, 0.3, self_reference=0.29, reaction=None)
    instance.ingest(substrate)

    applied = instance.decide("a recurring situation", NEUTRAL, 0.3, 0.2,
        reaction=None, variation=None)
    assert applied.contributions
    assert sum(share for _, share in applied.contributions) == pytest.approx(1.0)
    assert all(item_id in {0, 1, 2} for item_id, _ in applied.contributions)


def test_no_match_yields_no_contributions():
    # Reason-from-scratch: the caller attributes credit to the item that turn
    # newly wrote, so EAL hands back nothing rather than an arbitrary target.
    instance = EALInstance(view_position=0.0)
    assert instance.decide("anything", NEUTRAL, 0.3, 0.5,
        reaction=None, variation=None).contributions == ()


# ── Trust radius ────────────────────────────────────────────────────────────

def trusted_space():
    space = ClusterSpace(eps=0.4, min_samples=2)
    for _ in range(3):
        add(space, unit(1.0, 0.0, 0.0), NEUTRAL)
    return space


def test_no_credit_leaves_matching_exactly_as_it_was():
    # The limit that keeps the trust radius from being a behaviour change until
    # something has actually been credited — reached by evaluation, not a branch.
    space = trusted_space()
    query = unit(1.0, 0.35, 0.0)

    without = match(space, query)
    with_empty = match(space, query, balances={}, balance_scale=0.0)
    assert with_empty.trust == 1.0
    assert with_empty.confidence == pytest.approx(without.confidence)


def test_trust_is_bounded_to_one_over_e_and_e():
    space = trusted_space()
    query = unit(1.0, 0.2, 0.0)
    extreme_good = match(space, query, balances={0: 1e9, 1: 1e9, 2: 1e9},
                         balance_scale=1.0)
    extreme_bad = match(space, query, balances={0: -1e9, 1: -1e9, 2: -1e9},
                        balance_scale=1.0)
    assert extreme_good.trust == pytest.approx(math.e, rel=1e-6)
    assert extreme_bad.trust == pytest.approx(1.0 / math.e, rel=1e-6)


def test_good_standing_widens_the_radius_and_poor_standing_narrows_it():
    space = trusted_space()
    query = unit(1.0, 0.35, 0.0)
    neutral = match(space, query, balances={}, balance_scale=1.0).confidence
    good = match(space, query, balances={0: 2.0, 1: 2.0, 2: 2.0},
                 balance_scale=1.0).confidence
    poor = match(space, query, balances={0: -2.0, 1: -2.0, 2: -2.0},
                 balance_scale=1.0).confidence
    assert poor < neutral < good


def test_a_pattern_that_predicts_badly_eventually_stops_matching():
    # Unlearning without deletion: the radius shrinks continuously until the
    # blend goes to novelty and the AI reasons from scratch instead. No pruning
    # rule, no threshold, nothing removed from the store.
    space = trusted_space()
    query = unit(1.0, 0.5, 0.0)

    confidences = []
    for standing in (0.0, -1.0, -2.0, -4.0, -8.0):
        balances = {index: standing for index in range(3)}
        confidences.append(
            match(space, query, balances=balances, balance_scale=1.0).confidence
        )

    assert confidences == sorted(confidences, reverse=True)   # monotone decline
    assert confidences[-1] < confidences[0]
    assert confidences[-1] > 0.0                              # never snaps to zero
    assert len(space.clusters) == 1                           # nothing deleted


def test_the_trust_radius_cannot_suppress_an_exact_match():
    # CHARACTERISATION, and a real limit on "unlearning without deletion": at
    # distance zero the confidence is exp(0) = 1 whatever the radius, so an
    # exact repeat of a thoroughly discredited situation still matches fully.
    # The mechanism narrows what *else* reaches a pattern; it cannot disown the
    # pattern's own centre.
    space = trusted_space()
    centroid = space.clusters[0].centroid
    ruined = {index: -1e9 for index in range(3)}
    found = match(space, centroid, balances=ruined, balance_scale=1.0)
    assert found.trust == pytest.approx(1.0 / math.e, rel=1e-6)
    assert found.confidence == pytest.approx(1.0)


# ── Tokenisation (§18.57, §18.72, §18.76 Ruling 3) ───────────────────────────

def cosine(encoder, left, right):
    a, b = encoder.encode(left), encoder.encode(right)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_numerals_and_single_characters_are_content():
    # §18.57 measured these three colliding under scikit-learn's default
    # `\b\w\w+\b`, which drops every token under two word characters. The
    # cosines are §18.72's measured values, asserted so a pattern change that
    # silently reintroduces the collision fails here.
    encoder = HashingContentEncoder()
    assert cosine(encoder, "reflection 1 on x", "reflection 2 on x") == pytest.approx(0.75)
    assert cosine(encoder, "value 1.5 here", "value 9.9 here") == pytest.approx(
        0.4082, abs=1e-4)
    assert cosine(encoder, "a b c", "x y z") == pytest.approx(0.0)


def test_empty_and_punctuation_only_text_encodes_to_nothing():
    # §18.57 established that reading these as identical is *correct*: there is
    # nothing to encode. §18.76 Ruling 3 makes punctuation-is-not-content a
    # decision rather than an accident of the default regex, so it is asserted
    # here rather than left to whichever pattern happens to be configured.
    encoder = HashingContentEncoder()
    for text in ("", "   ", "... !? --", "\t\n"):
        vector = encoder.encode(text)
        assert np.count_nonzero(vector) == 0, f"{text!r} should encode to nothing"
        assert np.linalg.norm(vector) == pytest.approx(0.0)


def test_the_output_contract_consumers_depend_on_is_unchanged():
    # The properties §18.72's consumer map found downstream code relying on:
    # unit norm (equal block contribution), sparsity and index-as-identity
    # (sparse_content), and signed values (alternate_sign).
    encoder = HashingContentEncoder()
    vector = encoder.encode("the morning went better than I hoped")
    assert vector.shape == (1024,)
    assert vector.dtype == np.float64
    assert np.linalg.norm(vector) == pytest.approx(1.0)
    assert np.count_nonzero(vector) < 64          # sparse, not dense
    assert (vector < 0).any()                     # signed


def test_encoder_identity_names_every_parameter_that_moves_a_bucket():
    # A coarser identity would still look like a guard while no longer
    # detecting a real difference (see persistence.EncoderMismatch).
    identity = HashingContentEncoder().identity
    assert "1024" in identity
    assert TOKEN_PATTERN in identity
    assert HashingContentEncoder(256).identity != identity
