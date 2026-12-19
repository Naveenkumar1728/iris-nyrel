"""whisper.cpp base.en behind the `Transcriber` seam, with per-word confidence from its tokens.

**How per-word confidence is obtained, and what it costs.** pywhispercpp reports one
probability per SEGMENT (a geometric mean over the segment's tokens). The survey got per-word
values by forcing every segment to one word (`max_len=1, split_on_word=True`), which changes
how whisper.cpp segments its output and cost ~9% more compute. This adapter does neither: it
lets whisper.cpp decode exactly as it does by default, then reads the decoded tokens back
through the binding -- `whisper_full_get_token_id`, `whisper_full_get_token_p`,
`whisper_token_to_bytes` -- and groups them into words itself. Decoding is untouched, so the
measured 2.8% word error rate still applies, and the extra cost is a Python loop over tokens.

  * Special and timestamp tokens (id >= end-of-transcript) are skipped: they are not speech.
  * A token whose text begins with a space opens a new word, and so does the first token of each
    segment; other tokens continue the word they follow. Raw bytes are joined before decoding,
    so a character split across two tokens is not mangled.
  * A word's confidence is the GEOMETRIC MEAN of its tokens' probabilities -- the same statistic
    pywhispercpp uses per segment, applied per word. The product would be the joint probability
    of the whole word and would penalise long words simply for having more tokens; the geometric
    mean is length-normalised. PROVISIONAL: a calibration against misrecognised words, over far
    more than the three errors measured so far, would say which statistic tracks error best.
    A zero token probability gives exactly zero, which is the geometric mean, not a clamp.

**Weak, and treated as such.** On the lead's reading, correct words averaged 0.92 and the three
wrong ones 0.83. Continuous and carried; never used to decide that a word was misheard.
"""

from __future__ import annotations

import math
import os

import numpy as np

from nyrel import config
from nyrel.stt.transcript import HeardWord, Transcript, mark_annotations


class WhisperCppTranscriber:
    streams = False
    word_confidence = True

    def __init__(self, model: str | None = None, threads: int | None = None):
        import _pywhispercpp as pw
        from pywhispercpp.model import Model

        self._pw = pw
        self.model_name = model or config.STT_WHISPERCPP_MODEL
        self.name = f"whisper.cpp {self.model_name}"
        self._model = Model(self.model_name, n_threads=threads or os.cpu_count(),
                            print_realtime=False, print_progress=False)

    def _token_bytes(self, ctx, segment: int, index: int, token: int) -> bytes:
        pw = self._pw
        if hasattr(pw, "whisper_token_to_bytes"):
            raw = pw.whisper_token_to_bytes(ctx, token)
            return raw if isinstance(raw, bytes) else bytes(raw)
        return pw.whisper_full_get_token_text(ctx, segment, index).encode("utf-8")

    def transcribe(self, audio: np.ndarray, rate: int) -> Transcript:
        if rate != config.STT_RATE:
            raise ValueError(f"whisper.cpp takes {config.STT_RATE} Hz audio, got {rate}")
        samples = np.ascontiguousarray(audio, dtype=np.float32)
        segments = self._model.transcribe(samples)
        text = " ".join(s.text.strip() for s in segments if s.text.strip())

        pw, ctx = self._pw, self._model._ctx
        eot = pw.whisper_token_eot(ctx)
        groups: list[list] = []
        for i in range(pw.whisper_full_n_segments(ctx)):
            opens = True                                   # each segment starts a new word
            for j in range(pw.whisper_full_n_tokens(ctx, i)):
                token = pw.whisper_full_get_token_id(ctx, i, j)
                if token >= eot:
                    continue
                raw = self._token_bytes(ctx, i, j, token)
                p = float(pw.whisper_full_get_token_p(ctx, i, j))
                if opens or raw[:1] == b" " or not groups:
                    groups.append([raw, [p]])
                else:
                    groups[-1][0] += raw
                    groups[-1][1].append(p)
                opens = False

        texts, confidences = [], []
        for raw, ps in groups:
            word = raw.decode("utf-8", errors="replace").strip()
            if not word:
                continue
            if any(p == 0.0 for p in ps):
                confidence = 0.0
            elif all(p > 0.0 for p in ps):
                confidence = math.exp(sum(math.log(p) for p in ps) / len(ps))
            else:
                confidence = float("nan")                  # a negative probability: refused at the seam
            texts.append(word)
            confidences.append(confidence)
        # Annotations are marked over the whole sequence, so one split across words is found (D-ANN).
        words = [HeardWord(text=w, confidence=c, annotation=a)
                 for w, c, a in zip(texts, confidences, mark_annotations(texts))]
        return Transcript(text=text, words=tuple(words), audio_seconds=len(samples) / rate, engine=self.name)
