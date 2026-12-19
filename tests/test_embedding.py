"""The embedding content encoder (§18.75, §18.76 Rulings 1 and 3).

Marked `model` because it loads real weights; the default suite run skips it,
same tier as the other model-dependent tests (§18.42).
"""

import numpy as np
import pytest

from nyrel.eal.embedding import (
    MODEL_NAME,
    MODEL_REVISION,
    EmbeddingContentEncoder,
    carries_content,
)
from nyrel.eal.encoding import ESVCEncoder, HashingContentEncoder, make_content_encoder
from nyrel.emotion.pad import PADCoordinate
from nyrel.substrate import persistence
from nyrel.substrate.items import Origin
from nyrel.substrate.store import Substrate

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def encoder():
    return EmbeddingContentEncoder()


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# ── The content test, which needs no model ───────────────────────────────────

@pytest.mark.parametrize("text", ["", "   ", "... !? --", "\t\n", "?!", "—"])
def test_text_without_letters_or_numbers_carries_no_content(text):
    # §18.76 Ruling 3, expressed as a Unicode category test rather than as an
    # enumerated punctuation set.
    assert not carries_content(text)


@pytest.mark.parametrize("text", ["a", "1", "hello", "value 1.5", "ok!"])
def test_text_with_a_letter_or_number_carries_content(text):
    assert carries_content(text)


# ── Output contract ──────────────────────────────────────────────────────────

def test_the_embedding_is_dense_unit_norm_float32(encoder):
    vector = encoder.encode("the morning went better than I hoped")
    assert vector.shape == (384,)
    assert vector.dtype == np.float32
    assert np.linalg.norm(vector) == pytest.approx(1.0, rel=1e-5)
    assert np.count_nonzero(vector) == 384          # dense, unlike hashing


def test_the_zero_return_guard_holds_for_every_empty_shaped_input(encoder):
    # §18.75 measured the raw model returning a *non-zero unit vector* for "",
    # and a different one again for "... !? --". Without the guard the content
    # signature would move on an empty write. This is what stops it.
    for text in ("", "   ", "... !? --"):
        vector = encoder.encode(text)
        assert np.count_nonzero(vector) == 0, f"{text!r} should encode to nothing"
        assert vector.shape == (384,)
    assert np.count_nonzero(encoder.encode("a real sentence")) > 0


def test_synonymy_is_what_the_embedding_buys(encoder):
    # Exactly 0.000 under every lexical configuration tried (§18.73, §18.75).
    score = cosine(encoder.encode("I am tired"), encoder.encode("exhaustion has set in"))
    assert score > 0.3, f"synonymy should register, got {score}"


def test_numeric_collisions_are_worse_than_hashing_which_is_why_both_are_kept():
    # §18.76 Ruling 1's measured justification. If someone later "simplifies" by
    # dropping the tokenizer fix in favour of the embedding, this fails.
    embedding = EmbeddingContentEncoder()
    hashing = HashingContentEncoder()
    for left, right in (("reflection 1 on x", "reflection 2 on x"),
                        ("value 1.5 here", "value 9.9 here")):
        assert cosine(embedding.encode(left), embedding.encode(right)) > cosine(
            hashing.encode(left), hashing.encode(right)
        ), f"embedding should separate {left!r}/{right!r} *worse* than hashing"


# ── Identity, selection, and the persistence guard ───────────────────────────

def test_identity_pins_the_model_revision(encoder):
    identity = encoder.identity
    assert MODEL_NAME in identity
    assert MODEL_REVISION in identity
    assert identity != HashingContentEncoder().identity


def test_a_different_revision_is_a_different_identity():
    # §18.74: the specific model is part of the instance's identity, so a store
    # written under other weights must not load.
    other = EmbeddingContentEncoder(revision="0" * 40)
    assert other.identity != EmbeddingContentEncoder().identity
    # and asking costs no model load, so a store can be refused without weights
    from nyrel.eal import embedding as module

    loaded = len(module._MODELS)
    EmbeddingContentEncoder(revision="f" * 40).identity
    assert len(module._MODELS) == loaded


def test_the_factory_returns_each_encoder_by_name():
    assert isinstance(make_content_encoder("hashing"), HashingContentEncoder)
    assert isinstance(make_content_encoder("embedding"), EmbeddingContentEncoder)
    with pytest.raises(ValueError):
        make_content_encoder("nonsense")


def test_the_model_is_loaded_once_and_shared(encoder):
    # Constructing a second encoder with the same pin must not reload.
    from nyrel.eal import embedding as module

    encoder.dimensions                       # ensure loaded
    before = len(module._MODELS)
    second = EmbeddingContentEncoder()
    assert second.dimensions == encoder.dimensions
    assert len(module._MODELS) == before
    assert second._model is encoder._model


def test_a_store_written_under_the_other_encoder_is_refused(tmp_path):
    substrate = Substrate()
    substrate.write("synthetic fixture", PADCoordinate(0.0, 0.1, 0.2), 0.25,
                    Origin.LEAD, 0.15, self_reference=0.33, reaction=PADCoordinate(-0.26, -0.41, 0.52))
    path = tmp_path / "substrate.json"
    persistence.save(
        substrate, path, encoder_identity=HashingContentEncoder().identity
    )
    with pytest.raises(persistence.EncoderMismatch):
        persistence.load(
            path, encoder_identity=EmbeddingContentEncoder().identity
        )


def test_reencode_migrates_a_store_onto_the_embedding(tmp_path):
    substrate = Substrate()
    substrate.write("the morning went better than I hoped",
                    PADCoordinate(0.0, 0.1, 0.2), 0.25, Origin.LEAD, 0.15,
                    self_reference=0.33, reaction=PADCoordinate(0.31, -0.22, 0.14))
    path = tmp_path / "substrate.json"
    persistence.save(
        substrate, path, encoder_identity=HashingContentEncoder().identity
    )

    esvc = ESVCEncoder(EmbeddingContentEncoder())
    migrated = persistence.reencode(path, esvc)

    assert migrated == 1
    loaded = persistence.load(path, encoder_identity=esvc.content_identity)
    assert len(loaded.items[0].content_vector) == 384       # dense after migration
    assert loaded.items[0].content == "the morning went better than I hoped"


def test_an_empty_write_dilutes_the_signature_without_rotating_it():
    """The guard's actual effect on §18.40's quantity, stated precisely.

    `content_signature` is a recency-weighted *mean*, so a pending item adds to
    the denominator whatever it contributes to the numerator. An empty write
    therefore still moves the signature — it halves it here — and that is true
    of the hashing encoder too; it is not something this change introduced.

    What the zero-return guard buys is that the empty write contributes no
    *direction*: the signature is scaled, not rotated. Without it the model's
    non-zero unit vector for "   " would tilt the signature toward whatever the
    special tokens happen to encode.
    """
    substrate = Substrate()
    esvc = ESVCEncoder(EmbeddingContentEncoder())
    substrate.write("a first real item", PADCoordinate(0.0, 0.0, 0.0), 0.5,
                    Origin.LEAD, 0.1,
                    content_vector=esvc.sparse_content("a first real item"),
                    self_reference=None, reaction=None)
    before = substrate.content_signature()
    blank = substrate.content_signature(pending=esvc.sparse_content("   "))
    real = substrate.content_signature(pending=esvc.sparse_content("a different thing"))

    assert not np.allclose(blank, before)              # dilution is real
    assert cosine(blank, before) == pytest.approx(1.0, rel=1e-9)   # no rotation
    assert cosine(real, before) < 0.999                # a real write does rotate


def test_the_guard_is_what_prevents_rotation_on_an_empty_write():
    # The counterfactual, measured: the raw model returns a non-zero unit vector
    # for "   " (§18.75), and folding that in would rotate the signature.
    encoder = EmbeddingContentEncoder()
    raw = encoder._model.encode("   ", normalize_embeddings=True,
                                show_progress_bar=False)
    assert np.count_nonzero(raw) == 384
    assert np.count_nonzero(encoder.encode("   ")) == 0


# ── The truncation fix, on the real pinned model (lead's ruling of 2026-10-18) ─────────

def test_a_text_that_fits_encodes_to_the_same_bytes_as_before_the_fix():
    from nyrel import config
    from nyrel.eal.embedding import _load

    encoder = EmbeddingContentEncoder(config.MEANING_ENCODER_NAME, config.MEANING_ENCODER_REVISION)
    text = "the morning went better than I hoped"
    assert encoder.tokens(text) <= encoder.limit
    direct = _load(config.MEANING_ENCODER_NAME, config.MEANING_ENCODER_REVISION).encode(
        text, normalize_embeddings=True, show_progress_bar=False)
    assert encoder.encode(text).tobytes() == direct.tobytes()


def test_a_long_text_is_no_longer_cut_at_its_opening():
    from nyrel import config
    from nyrel.eal.embedding import _load

    encoder = EmbeddingContentEncoder(config.MEANING_ENCODER_NAME, config.MEANING_ENCODER_REVISION)
    opening = "Hey there, it is nice to meet you and I hope the day has been kind. " * 4
    text = opening + "The violin was tuned before the concert in the old hall."
    assert encoder.tokens(text) > encoder.limit
    model = _load(config.MEANING_ENCODER_NAME, config.MEANING_ENCODER_REVISION)
    cut = model.encode(text, normalize_embeddings=True, show_progress_bar=False)   # what she had
    pieces = encoder.pieces(text)
    assert all(encoder.tokens(p) <= encoder.limit for p in pieces)
    assert pieces[-1] == "The violin was tuned before the concert in the old hall."
    fixed = encoder.encode(text)
    tail = model.encode(pieces[-1], normalize_embeddings=True, show_progress_bar=False)
    assert cosine(fixed, tail) > cosine(cut, tail)          # the ending now counts
    mean = np.mean([model.encode(p, normalize_embeddings=True, show_progress_bar=False) for p in pieces], axis=0)
    assert np.allclose(fixed, mean / np.linalg.norm(mean), atol=1e-6)
