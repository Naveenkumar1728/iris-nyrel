"""ESVC vector construction (§8).

Two blocks, concatenated:

* **Content** — the text through the selected `ContentEncoder`, unit-norm.
  Two exist and both are kept (§18.76 Ruling 1): `HashingContentEncoder`, and
  `EmbeddingContentEncoder` in `eal/embedding.py`. `config.CONTENT_ENCODER`
  selects one, and it is injected at construction rather than branched on at
  use. Hashing was chosen over TF-IDF because it is stateless and
  fixed-dimensional: a vector computed at write #1 stays comparable to one
  computed at write #10,000, with no vocabulary drifting underneath as the store
  grows. A TF-IDF space would have to be refit as vocabulary changed, and every
  historical vector would silently stop meaning what it meant.
* **Situational** — PAD, amplitude, self-referentiality weight, each divided by
  its own measured running scale and the block then L2-normalised.

Both blocks arrive unit-norm, so they contribute equally to the composite by
construction. There is no mixing constant to pick, which is deliberate: a
hand-set content-versus-situation weight would be exactly the kind of design-time
guess §10's measured-not-decided principle exists to avoid.

**A stored item and a live situation encode through the identical path.**
`encode` takes the four quantities both of them have — text, coordinate,
amplitude, self-referentiality — so they land in one space by construction
rather than through a conversion step. This is what makes "match the current
situation against clustered experience" well-defined rather than an analogy.

**Lexical, honestly — for the hashing encoder.** Hashing matches wording. The
same situation described in different words will not match and will register as
novel instead (§18.15).

**A local embedding model was originally rejected for this, on two grounds, and
the second has since been answered.** The reasoning was: it breaks the
classical-ML package boundary, and cluster identity would come to depend on a
model whose replacement would silently invalidate every accumulated pattern
weight. The first still stands and is accepted as a cost. The second was
answered by §18.74's ruling — the specific models an instance runs on *are* part
of that instance's identity rather than swappable infrastructure, so a
replacement producing a different individual is the property working rather than
a fragility. Version pinning became identity preservation, and the encoder pins
its model by revision for that reason. The original objection is kept here
because it is the argument the ruling answers, not a mistake to be deleted.

`ContentEncoder` remained a swappable interface throughout, which is what let
the semantic backend arrive without any clustering code changing.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from nyrel import config
from nyrel.emotion.pad import PADCoordinate
from nyrel.qc.delta import RunningScale
from nyrel.substrate.items import MemoryItem

TOKEN_PATTERN = r"(?u)\b\w+\b"
"""Which character runs count as one token. See `HashingContentEncoder`."""


class ContentEncoder(Protocol):
    """Text to a fixed-width vector. The seam a semantic backend slots into."""

    @property
    def dimensions(self) -> int: ...

    @property
    def identity(self) -> str: ...
    """What produced these vectors. Written into the persisted store so a store
    encoded by one configuration cannot be silently loaded under another — the
    vectors would be in a different space and nothing downstream would notice
    (§18.72). Any change that moves a text to a different bucket must change
    this string."""

    def encode(self, text: str) -> np.ndarray: ...


def make_content_encoder(name: str | None = None) -> ContentEncoder:
    """The selected content encoder, constructed once and injected.

    Selection happens here, at construction, rather than as a branch at any use
    site: every consumer receives an object satisfying the Protocol and none of
    them asks which kind it is. The embedding module is imported lazily so that
    `torch` is not pulled into processes that never encode with it.
    """
    chosen = config.CONTENT_ENCODER if name is None else name
    if chosen == "hashing":
        return HashingContentEncoder()
    if chosen == "embedding":
        from nyrel.eal.embedding import EmbeddingContentEncoder

        return EmbeddingContentEncoder()
    raise ValueError(
        f"unknown content encoder {chosen!r}; expected 'hashing' or 'embedding'"
    )


class HashingContentEncoder:
    """Stateless hashed bag-of-words, L2-normalised.

    Stateless is the whole point: no vocabulary is fitted, so nothing about the
    mapping depends on what has been written so far.
    """

    def __init__(self, dimensions: int = config.ESVC_CONTENT_DIMENSIONS) -> None:
        if dimensions <= 0:
            raise ValueError(f"dimensions must be positive, got {dimensions}")
        self._dimensions = dimensions
        self._token_pattern = TOKEN_PATTERN
        self._vectorizer = HashingVectorizer(
            n_features=dimensions,
            norm="l2",
            # Single characters and numerals are content. scikit-learn's default
            # `\b\w\w+\b` drops every token under two word characters, so
            # "reflection 1"/"reflection 2" and "value 1.5"/"value 9.9" encoded
            # identically (§18.57). This pattern separates them — measured 0.750
            # and 0.408 — and distinguishes "a b c" from "x y z" (§18.72).
            #
            # `\S+` was rejected: it makes "... !? --" a non-zero vector, moving
            # the content signature on punctuation-only writes and breaking the
            # empty-input guard §18.57 established. Punctuation-is-not-content is
            # now §18.76's Ruling 3, not an accident of the default regex.
            token_pattern=self._token_pattern,
            # Signed hashing so collisions cancel in expectation rather than
            # accumulating bias, which matters because the composite is compared
            # by cosine.
            alternate_sign=True,
        )

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def identity(self) -> str:
        """Descriptive rather than hashed, so the store stays human-inspectable
        as `substrate/persistence.py` intends. Every parameter that changes which
        bucket a text lands in belongs here; a coarser string would still look
        like a guard while no longer detecting a real difference."""
        return f"hashing/{self._dimensions}/{self._token_pattern}/alternate_sign"

    def encode(self, text: str) -> np.ndarray:
        return self._vectorizer.transform([text]).toarray()[0]


class ESVCEncoder:
    """Builds the composite ESVC vector.

    Owns the situational block's measured scales, so an encoder instance belongs
    to one EAL instance. Micro-AI #2 and #3 hold separate cluster spaces (§8) and
    therefore separate encoders; their vectors are never compared across
    instances, so the scales diverging is correct rather than a problem.
    """

    def __init__(
        self,
        content_encoder: ContentEncoder | None = None,
        alpha: float = config.ESVC_SCALE_EMA_ALPHA,
    ) -> None:
        self._content = content_encoder or make_content_encoder()
        # One measured scale PER situational component, not one shared across all five. A
        # component can now be absent (loudness for her thoughts, R8; self-reference with no
        # memory, R6), and `RunningScale` bias-corrects with a single observation count — so
        # skipping one component inside a shared scale would misstate the others' correction.
        # Each component's scale observes only when that component exists.
        self._scales = tuple(
            RunningScale(1, alpha) for _ in range(config.ESVC_SITUATIONAL_DIMENSIONS)
        )

    @property
    def dimensions(self) -> int:
        return (self._content.dimensions + config.ESVC_SITUATIONAL_DIMENSIONS
                + config.ESVC_REACTION_DIMENSIONS)

    @property
    def content_identity(self) -> str:
        """The content encoder's identity, for the persisted store's guard."""
        return self._content.identity

    def encode(
        self,
        content: str,
        pad: PADCoordinate,
        amplitude: float | None,
        self_referentiality: float | None,
        reaction: PADCoordinate | None,
        *,
        update: bool = True,
    ) -> np.ndarray:
        """Encode a situation or an item into the composite space.

        Three blocks: content, situational, and — D1(b) — her READ REACTION to the words
        (`reaction`, Q1's reading; None when nothing was read). The reaction block is the
        reading's direction, unit length, exactly the form measured on the 1.1 set
        (`artifacts/revision_2026_09/s4_signature.py`): two sentences that share words but
        were felt oppositely point opposite ways in it. It carries no running scale — the
        reading is already in pole units — and when there was no reading its three
        components are NaN and every distance compares the blocks both vectors have.

        `amplitude` and `self_referentiality` may be None — ABSENT, not zero (R8, R6). An
        absent component is NaN in the returned vector, is not folded into its scale, and is
        left out of the situational block's normalisation; every distance in `eal.clustering`
        then compares only the components both vectors have.

        Args:
            update: whether to fold the situational values into the running
                scales. False when encoding a query — a live situation being
                matched has not been written to the substrate, and letting it
                move the scales would make the measurement depend on how often
                the instance was asked rather than on what it has stored.
        """
        content_block = self._content.encode(content)

        raw = (pad.pleasure, pad.arousal, pad.dominance, amplitude, self_referentiality)
        scaled = np.full(len(raw), np.nan)
        for index, value in enumerate(raw):
            if value is None:
                continue
            scale = self._scales[index]
            measured = scale.observe([value]) if update else scale.scale_for([value])
            scaled[index] = value / (float(measured[0]) + config.ESVC_SCALE_EPSILON)
        present = ~np.isnan(scaled)
        situational_block = scaled.copy()
        situational_block[present] = scaled[present] / (
            np.linalg.norm(scaled[present]) + config.ESVC_SCALE_EPSILON
        )

        reaction_block = np.full(config.ESVC_REACTION_DIMENSIONS, np.nan)
        if reaction is not None:
            reading = reaction.to_array()
            reaction_block = reading / (np.linalg.norm(reading) + config.ESVC_SCALE_EPSILON)

        return np.concatenate([content_block, situational_block, reaction_block])

    def sparse_content(self, text: str) -> tuple[tuple[int, float], ...]:
        """The content block as (index, value) pairs, for storage on an item.

        Stateless — no fitted vocabulary, no running scale — so the same text
        always gives the same result and storing it duplicates nothing. The
        situational block is deliberately excluded: it is normalised against each
        instance's own measured scale and is therefore per-instance.
        """
        block = self._content.encode(text)
        return tuple(
            (int(index), float(block[index]))
            for index in np.flatnonzero(block)
        )

    def encode_item(self, item: MemoryItem, *, update: bool = True) -> np.ndarray:
        """A stored item through the same path a live situation takes.

        The self-reference slot carries the item's own MEASURED self-reference (D3), the
        quantity a live situation carries there too — absent on both sides when there was no
        evidence. Before D3 a stored item put its weight in this slot, so the slot compared a
        measured self-reference against a weight.
        """
        return self.encode(
            item.content,
            item.pad,
            item.amplitude,
            item.self_reference,
            item.reaction,
            update=update,
        )
