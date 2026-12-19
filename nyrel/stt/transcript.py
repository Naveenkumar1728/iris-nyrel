"""The transcript, the transcriber protocols, and validation at the seam. No engine import."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np

_ANNOTATION = re.compile(r"^[\[\(].*[\]\)][.,!?]*$")
_ASIDE = re.compile(r"^\*[^*]+\*[.,!?]*$")
"""An engine aside such as "*laughs*": wrapped, like a bracketed annotation (D-ANN)."""
_SYMBOLS = re.compile(r"^[♩-♯]+[.,!?]*$")
"""Music notes alone ("♪"), which the engine writes for music it heard (D-ANN)."""
_OPENS, _CLOSES = re.compile(r"^[\[\(]"), re.compile(r"[\]\)][.,!?]*$")


class TranscriptError(ValueError):
    """A transcript refused at the seam: it carries no usable speech."""


@dataclass(frozen=True)
class HeardWord:
    text: str
    confidence: float
    """The engine's own confidence in this word, in [0, 1]. Continuous; weakly informative
    (0.92 correct vs 0.83 wrong on real speech, n=3 wrong). A gradient, never a verdict."""
    annotation: bool
    """True for an engine annotation such as "[BLANK_AUDIO]", "(music)" or "*laughs*": text the
    engine emitted that is not a spoken word. Marked here, and LEFT OUT of what reaches her
    (`Transcript.spoken`, the lead's ruling D-ANN of 2026-10-19); the raw text keeps it."""


@dataclass(frozen=True)
class Transcript:
    text: str
    """What the engine wrote, annotations and all: the RAW transcript, for the log."""
    words: tuple[HeardWord, ...]
    audio_seconds: float
    engine: str

    @property
    def spoken(self) -> str:
        """What reaches her: the lead's words with the engine's annotations left out (D-ANN).

        With no annotation, this IS the raw text, byte for byte. With one, it is his words in
        order, each exactly as heard, joined by single spaces — only the annotations and the
        whitespace around them are gone. His words are never edited."""
        if not any(word.annotation for word in self.words):
            return self.text
        return " ".join(word.text.strip() for word in self.words if not word.annotation)


class Transcriber(Protocol):
    """Audio at a stated rate in, a transcript out. Batch."""

    streams: bool
    """Whether this engine also satisfies `StreamingTranscriber`."""

    word_confidence: bool
    """Whether `HeardWord.confidence` comes from the engine. An engine that cannot supply it
    must say so here; the seam refuses a transcript that pretends otherwise."""

    def transcribe(self, audio: np.ndarray, rate: int) -> Transcript: ...


class StreamingTranscriber(Transcriber, Protocol):
    """Incremental decoding, for §16 Direction A. DEFERRED: nothing implements this yet.

    Declared now so the seam does not have to change when an engine arrives: `feed` returns a
    provisional transcript of everything heard so far (or None), `finish` the final one. A
    streaming engine used in batch mode is simply `feed` once and `finish`.
    """

    def feed(self, chunk: np.ndarray, rate: int) -> Transcript | None: ...

    def finish(self) -> Transcript: ...


def validate(transcript: Transcript) -> Transcript:
    """Refuse a transcript with no speech, or with confidences outside their stated range.

    Refused, never repaired: an out-of-range confidence is evidence the engine's output was
    misread, and clamping it would destroy that evidence (§17).
    """
    if not transcript.text or not transcript.text.strip():
        raise TranscriptError("no text: the engine heard nothing it could write down")
    for word in transcript.words:
        if not isinstance(word.confidence, float) or not math.isfinite(word.confidence):
            raise TranscriptError(f"non-finite confidence {word.confidence!r} for {word.text!r}")
        if not 0.0 <= word.confidence <= 1.0:
            raise TranscriptError(f"confidence {word.confidence} outside [0, 1] for {word.text!r}; refused, not clamped")
    spoken = [w for w in transcript.words if not w.annotation and re.search(r"[A-Za-z]", w.text)]
    if not spoken:
        raise TranscriptError(f"no spoken word, only {[w.text for w in transcript.words]!r}")
    joined = " ".join(w.text.strip() for w in transcript.words)
    if " ".join(joined.split()) != " ".join(transcript.text.split()):
        raise TranscriptError("the words do not reproduce the transcript text; refusing to pair "
                              "confidences with the wrong words")
    return transcript


def is_annotation(text: str) -> bool:
    """One word that is an engine annotation on its own: bracketed, an aside, or music notes."""
    word = text.strip()
    return bool(_ANNOTATION.match(word) or _ASIDE.match(word) or _SYMBOLS.match(word))


def mark_annotations(words) -> list[bool]:
    """Which of these heard words are engine annotations (D-ANN).

    A word is one on its own (`is_annotation`), or it is part of a bracketed span the engine
    split across words — "(music playing)" arrives as "(music" and "playing)". A span counts
    only if it CLOSES: a bracket the lead opened and never closed is his words, not the
    engine's. A structural rule about the engine's markup, not a list of words."""
    texts = [w.strip() for w in words]
    flags = [is_annotation(w) for w in texts]
    i = 0
    while i < len(texts):
        if not flags[i] and _OPENS.match(texts[i]) and not _CLOSES.search(texts[i]):
            end = next((j for j in range(i + 1, len(texts)) if _CLOSES.search(texts[j])), None)
            if end is not None and not any(_OPENS.match(texts[k]) for k in range(i + 1, end + 1)):
                for k in range(i, end + 1):
                    flags[k] = True
                i = end + 1
                continue
        i += 1
    return flags
