"""Sentence-embedding content encoder (§18.75, §18.76 Ruling 1).

Sits behind the same `ContentEncoder` seam as `HashingContentEncoder` and is
selected by `config.CONTENT_ENCODER`. It does **not** replace the hashing
encoder: §18.75 measured the embedding as *worse* on the numeric collisions
§18.72's token-pattern fix resolves — "reflection 1"/"2" at 0.940 against the
tokenizer fix's 0.750 — because embeddings treat digits as near-interchangeable.
The two are complementary, which is what §18.76 Ruling 1 records.

What it buys: synonymy, which no lexical method reaches. "I am tired" against
"exhaustion has set in" measured 0.479 here and exactly 0.000 under every
lexical configuration tried.

**The model is pinned by revision, not by name.** §18.74 rules that the specific
models an instance runs on are part of that instance's identity rather than
swappable infrastructure, so the revision is fixed in code and travels in the
encoder's `identity` string. A store written under one revision will not load
under another; that is the ruling working, not a bug.

Imported lazily by `encoding.make_content_encoder` so that `torch` — 762 MB
unpacked — is not pulled into every process that merely imports `nyrel.eal`.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

_MODELS: dict[tuple[str, str], object] = {}
"""Loaded models, keyed by (name, revision).

Module level rather than per-instance: constructing a second encoder with the
same pin reuses the loaded model instead of paying the load again. Nothing here
is mutable state about the *instance* — the model is a fixed artefact — so
sharing it across encoders changes no result.
"""


def _load(name: str, revision: str):
    key = (name, revision)
    if key not in _MODELS:
        from sentence_transformers import SentenceTransformer

        _MODELS[key] = SentenceTransformer(name, revision=revision)
    return _MODELS[key]


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")


def sentences(text: str) -> list[str]:
    """A text's sentences, by its own punctuation (. ! ? and the CJK forms) and line breaks;
    pieces with no letter or digit dropped (Ruling 3). A boundary taken from the data, not
    chosen: the same split gates v1–v3 measured. Used for the truncation fix (2026-10-18)."""
    out = []
    for line in text.splitlines():
        for piece in _SENTENCE_END.split(line):
            piece = piece.strip()
            if carries_content(piece):
                out.append(piece)
    return out


def carries_content(text: str) -> bool:
    """Does this text contain anything the encoder should represent?

    §18.76 Ruling 3: a write producing no content tokens, and a write consisting
    only of punctuation, both encode to nothing. Expressed as a Unicode general
    category test — does any character belong to a Letter or Number category —
    rather than as an enumerated set of punctuation marks. The category is a
    property of the character in the Unicode standard, so this needs no
    hand-written list and behaves the same in any script.

    The *decision* that punctuation alone is not content is still authored;
    Ruling 3 took it, and this is only its structural expression.

    Note the edge Ruling 3 did not address: symbols (Unicode category `S`,
    which includes emoji and `+`) are treated as non-content here, because they
    are neither Letter nor Number. Flagged rather than settled.
    """
    return any(unicodedata.category(character)[0] in "LN" for character in text)


class EmbeddingContentEncoder:
    """Dense sentence embeddings, unit-norm.

    Unit norm via `normalize_embeddings=True` is not cosmetic: `ESVCEncoder`
    concatenates the content and situational blocks and relies on both arriving
    unit-norm so neither dominates by construction.
    """

    def __init__(
        self, name: str = MODEL_NAME, revision: str = MODEL_REVISION
    ) -> None:
        self._name = name
        self._revision = revision
        self._loaded = None

    @property
    def _model(self):
        if self._loaded is None:
            self._loaded = _load(self._name, self._revision)
        return self._loaded

    @property
    def dimensions(self) -> int:
        # Asking the model rather than hardcoding 384: the width is a property of
        # the pinned artefact, and a wrong constant here would misalign every
        # stored vector silently. `get_sentence_embedding_dimension` is the older
        # spelling and warns; prefer the current name where it exists.
        model = self._model
        getter = getattr(
            model, "get_embedding_dimension", None
        ) or model.get_sentence_embedding_dimension
        return int(getter())

    @property
    def identity(self) -> str:
        """Includes the revision, so a store written under one set of weights is
        refused under another (§18.74). Same rule as `HashingContentEncoder`:
        every parameter that changes the output belongs here.

        Width is deliberately *not* included. It is determined by the revision
        rather than independent of it, so it adds no discriminating power — and
        including it would make `identity` require loading 90MB of weights,
        which `persistence.load` must not have to do merely to refuse a store."""
        return f"embedding/{self._name}@{self._revision}/normalized/sentence-pieces"

    # ── Never cut (the lead's ruling of 2026-10-18) ──────────────────────────
    # The pinned model reads at most `max_seq_length` tokens (75 for nli-mpnet) and the library
    # drops the rest SILENTLY. Measured on gate v3's lives: 34% of items were longer, so every
    # match, relevance, memory match and self-reference of a long memory was about its opening,
    # and 111 D6 surfacing decisions came out the other way (§18 item 145). Ruled: a text over
    # the limit is encoded in sentence-sized pieces and the pieces averaged; a text that fits is
    # unchanged — the same call, the same bytes — so nothing measured on short sentences (the
    # relevance floor among them) moves. The suffix on `identity` above is that change of output.

    @property
    def limit(self) -> int:
        """Most tokens the model reads, its own start and end tokens included."""
        return int(self._model.max_seq_length)

    def tokens(self, text: str) -> int:
        return len(self._model.tokenizer(text)["input_ids"])

    def pieces(self, text: str) -> list[str]:
        """`text` as consecutive pieces that each fit: its sentences; a sentence too long, split
        at word boundaries; a run with no spaces still too long (CJK, code), split into token
        windows. Every character is in some piece, in order — nothing is dropped or refused."""
        out = []
        for sentence in sentences(text) or [text]:
            for part in self._by_words(sentence):
                out.extend(self._by_tokens(part))
        return out

    def _by_words(self, sentence: str) -> list[str]:
        if self.tokens(sentence) <= self.limit:
            return [sentence]
        out, current = [], []
        for word in sentence.split():
            if current and self.tokens(" ".join(current + [word])) > self.limit:
                out.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            out.append(" ".join(current))
        return out

    def _by_tokens(self, part: str) -> list[str]:
        if self.tokens(part) <= self.limit:
            return [part]
        tokenizer = self._model.tokenizer
        ids = tokenizer(part, add_special_tokens=False)["input_ids"]
        width = self.limit - self.tokens("")
        while width > 0:
            windows = [tokenizer.decode(ids[i:i + width]) for i in range(0, len(ids), width)]
            if all(self.tokens(w) <= self.limit for w in windows):
                return windows
            width -= 1          # re-tokenising a decoded window can come out a token longer
        raise ValueError(f"no window of {part[:40]!r} fits the encoder; refused rather than cut")

    def encode(self, text: str) -> np.ndarray:
        if not carries_content(text):
            return np.zeros(self.dimensions, dtype=np.float32)
        if self.tokens(text) <= self.limit:
            return self._model.encode(
                text, normalize_embeddings=True, show_progress_bar=False
            )
        # One call per piece, so no piece's vector depends on another's padding in a batch.
        vectors = [np.asarray(self._model.encode(piece, normalize_embeddings=True,
                                                 show_progress_bar=False), dtype=np.float64)
                   for piece in self.pieces(text) if carries_content(piece)]
        mean = np.mean(vectors, axis=0)
        norm = float(np.linalg.norm(mean))
        if norm == 0.0:
            return np.zeros(self.dimensions, dtype=np.float32)
        return (mean / norm).astype(np.float32)
