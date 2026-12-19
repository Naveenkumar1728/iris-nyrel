"""The truncation fix (lead's ruling of 2026-10-18), stub tier: a fake model with a tiny limit.

Before: the pinned meaning encoder reads at most 75 tokens and silently dropped the rest, so
every match, relevance, memory match and self-reference of a long memory was about its opening
(measured on gate v3's lives: 34% of items cut, 111 D6 surfacing decisions flipped).

Ruled: a text over the encoder's limit is encoded in sentence-sized pieces and the pieces'
vectors averaged; a text under the limit is unchanged. Pinned here:
* a text that fits is encoded exactly as before — the same single call, the same bytes;
* a longer text is NEVER cut: no call to the model receives more than it reads, and every
  character of the text is in some piece, in order;
* a sentence too long is split at word boundaries, and a run with no spaces (CJK, code) into
  token windows — nothing is dropped, nothing refused;
* the encoder's identity changes (its output changed), so a store written before is refused
  until re-derived, and `persistence.reencode` re-derives her whole-state file too.
"""

import json

import numpy as np
import pytest

from nyrel import config
from nyrel.eal import embedding
from nyrel.eal.embedding import EmbeddingContentEncoder, sentences
from nyrel.eal.encoding import ESVCEncoder, HashingContentEncoder

NAME, REVISION = config.MEANING_ENCODER_NAME, config.MEANING_ENCODER_REVISION
LIMIT = 24      # a test value: the fake reads 22 characters plus its two boundary tokens


class FakeTokenizer:
    """One token per character, plus a start and an end token."""

    def __call__(self, text, add_special_tokens=True):
        ids = [ord(c) for c in text]
        return {"input_ids": ([0] + ids + [1]) if add_special_tokens else ids}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class FakeModel:
    max_seq_length = LIMIT

    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.calls = []
        self.overlong = []
        self._hash = HashingContentEncoder(64)

    def get_embedding_dimension(self):
        return 64

    def vector(self, text):
        v = self._hash.encode(text).astype(np.float32)
        return v if np.linalg.norm(v) else np.eye(64, dtype=np.float32)[0]

    def encode(self, text, normalize_embeddings=True, show_progress_bar=False):
        assert isinstance(text, str), "one text per call, so nothing depends on batch padding"
        self.calls.append(text)
        if len(text) + 2 > self.max_seq_length:
            self.overlong.append(text)              # a real model would cut it silently
        return self.vector(text)


@pytest.fixture
def fake(monkeypatch):
    model = FakeModel()
    monkeypatch.setitem(embedding._MODELS, (NAME, REVISION), model)
    return model


def test_a_text_that_fits_is_encoded_exactly_as_before(fake):
    encoder = EmbeddingContentEncoder(NAME, REVISION)
    text = "short and sweet."
    vector = encoder.encode(text)
    assert fake.calls == [text]
    assert vector.tobytes() == fake.vector(text).tobytes()


def test_a_long_text_is_encoded_in_pieces_and_averaged_never_cut(fake):
    encoder = EmbeddingContentEncoder(NAME, REVISION)
    text = "The first sentence is here. A second one follows it. And then a much longer third sentence runs on and on."
    vector = encoder.encode(text)
    assert fake.overlong == []                                  # no call was handed too much
    pieces = fake.calls
    assert " ".join(pieces).split() == text.split()             # every word, in order
    mean = np.mean([fake.vector(p).astype(np.float64) for p in pieces], axis=0)
    assert np.allclose(vector, mean / np.linalg.norm(mean), atol=1e-6)
    assert vector.dtype == np.float32 and np.linalg.norm(vector) == pytest.approx(1.0, rel=1e-5)


def test_a_run_with_no_spaces_is_split_into_token_windows_and_nothing_is_dropped(fake):
    encoder = EmbeddingContentEncoder(NAME, REVISION)
    text = "这是一个没有空格的很长的句子它一直写下去没有停下来的地方也没有标点"
    encoder.encode(text)
    assert fake.overlong == []
    assert "".join(fake.calls) == text


def test_the_pieces_follow_the_texts_own_sentences(fake):
    assert sentences("One. Two! Three?\nFour 。 ...") == ["One.", "Two!", "Three?", "Four 。"]


def test_empty_shaped_text_still_encodes_to_nothing(fake):
    encoder = EmbeddingContentEncoder(NAME, REVISION)
    assert np.count_nonzero(encoder.encode("... !? --")) == 0 and fake.calls == []


def test_the_identity_changed_because_the_output_did_and_its_floor_is_registered():
    identity = EmbeddingContentEncoder(NAME, REVISION).identity
    assert identity != f"embedding/{NAME}@{REVISION}/normalized"
    assert config.RELEVANCE_NOISE_FLOORS[identity] == 0.3173
    assert f"embedding/{NAME}@{REVISION}/normalized" not in config.RELEVANCE_NOISE_FLOORS


def test_her_whole_state_file_can_be_re_derived_for_the_new_encoder(fake, tmp_path):
    from nyrel.runtime.orchestrator import Orchestrator
    from nyrel.runtime.reasoner import StubReasoner
    from nyrel.substrate import persistence
    from nyrel.substrate.persistence import EncoderMismatch

    old = Orchestrator(reasoner=StubReasoner(), rng=np.random.default_rng(1))   # hashing
    assert old.run_genesis(max_iterations=64).converged
    old.take_turn("a long enough sentence to be cut into pieces by the fake model here.", 0.1)
    path = tmp_path / "her_state.json"
    old.save(path)
    new_encoder = EmbeddingContentEncoder(NAME, REVISION)
    with pytest.raises(EncoderMismatch):
        Orchestrator.restore(path, reasoner=StubReasoner(), content_encoder=new_encoder)
    count = persistence.reencode(path, ESVCEncoder(new_encoder))
    assert count == len(old.substrate)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["substrate"]["content_encoder"] == new_encoder.identity
    restored = Orchestrator.restore(path, reasoner=StubReasoner(), content_encoder=new_encoder)
    assert [i.content for i in restored.substrate.items] == [i.content for i in old.substrate.items]
    assert restored.substrate.main_emotion == old.substrate.main_emotion
