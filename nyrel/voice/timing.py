"""Timing on the delivery path: alignment, silence insertion, and where lengthening falls.

Pure numpy, no engine import, so every property here is testable in the stub tier.

**Alignment from fractional durations.** A duration-predicting TTS model gives each
phoneme a fractional length in frames and then rounds it. Rounding each phoneme is a
quantiser applied N times: a small change in a delivery control moves no boundary
until some phoneme crosses a half frame, so regions of the control render
byte-identical audio (measured on Kokoro: 3 distinct renders of 21 across a gain
sweep). `alignment(soft=True)` instead shares each frame between the phonemes whose
intervals overlap it, in proportion to the overlap, so boundaries move continuously
(21 of 21). One integer remains -- the utterance's total frame count -- and the
boundaries are rescaled to fit it exactly. `soft=False` reproduces the model's own
rounding, which is what fidelity checks compare against.

**Silence insertion with a fade whose depth starts at zero.** A hesitation is an
absence of sound, inserted after decoding (lengthening the gap inside the model was
measured to render as a drawl at speech level). A fixed fade would duck the speech
even for a vanishing pause -- a step at zero -- so the fade depth is
1 - exp(-seconds / VOICE_FADE_SECONDS): exactly zero for a zero-length pause, whose
render is then byte-identical to no pause at all.

**Where pre-pausal lengthening falls.** On a word's FINAL phonemes, weighted
exp(-(distance from the end) / VOICE_PRE_PAUSAL_SPAN), normalised so the frames added
total exactly the lengthening asked for. Punctuation carries no phoneme and is never
lengthened: a comma's id is the model's own syntactic pause, owned by §14's pause
length, not a sound to stretch. That exclusion is structural -- a character class,
not a value threshold.
"""

from __future__ import annotations

import numpy as np

from nyrel import config

PUNCTUATION = frozenset(';:,.!?¡¿—…"«»“”()')


def boundaries(frac: np.ndarray, soft: bool) -> tuple[np.ndarray, int]:
    """Per-id frame boundaries and total frames, exactly as `alignment` builds them."""
    frac = np.asarray(frac, dtype=float)
    if not soft:
        dur = np.clip(np.round(frac), 1, None).astype(int)
        return np.concatenate([[0], np.cumsum(dur)]).astype(float), int(dur.sum())
    frac = np.maximum(frac, 1.0)          # the model's own rule: every id gets >= 1 frame
    bounds = np.concatenate([[0.0], np.cumsum(frac)])
    total = max(int(np.round(bounds[-1])), len(frac))
    return bounds * (total / bounds[-1]), total


def alignment(frac: np.ndarray, soft: bool) -> np.ndarray:
    """Id x frame alignment matrix from per-id durations in frames."""
    bounds, total = boundaries(frac, soft)
    n = len(frac)
    A = np.zeros((n, total), dtype=np.float32)
    if not soft:
        dur = np.diff(bounds).astype(int)
        A[np.repeat(np.arange(n), dur), np.arange(total)] = 1.0
        return A
    for k in range(n):
        a, b = bounds[k], bounds[k + 1]
        for f in range(int(np.floor(a)), min(int(np.ceil(b)), total)):
            overlap = min(b, f + 1) - max(a, f)
            if overlap > 0:
                A[k, f] = overlap
    return A


def insert_silences(audio: np.ndarray, cuts, sr: int = config.VOICE_SAMPLE_RATE,
                    tau: float = config.VOICE_FADE_SECONDS):
    """Insert silence at fractional sample positions, with continuous-depth fades.

    `cuts` is a list of (sample_position, seconds). Returns (audio, placements), each
    placement recording where the silence landed in the OUTPUT.
    """
    if not cuts:
        return audio, []
    n_fade = int(round(tau * sr))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n_fade))       # 0 -> 1
    gain = np.ones(len(audio))
    ordered = sorted(cuts)
    for position, seconds in ordered:
        c = int(round(position))
        depth = 1.0 - np.exp(-seconds / tau)
        lo = max(0, c - n_fade)
        gain[lo:c] *= 1.0 - depth * ramp[n_fade - (c - lo):]
        hi = min(len(audio), c + n_fade)
        gain[c:hi] *= 1.0 - depth * ramp[::-1][:hi - c]
    shaped = audio * gain
    parts, placements, previous, offset = [], [], 0, 0
    for position, seconds in ordered:
        c = int(round(position))
        n = int(round(seconds * sr))
        parts.append(shaped[previous:c])
        parts.append(np.zeros(n, dtype=audio.dtype))
        placements.append({"at_output_sample": c + offset, "samples": n, "seconds": float(seconds),
                           "fade_depth": float(1.0 - np.exp(-seconds / tau))})
        offset += n
        previous = c
    parts.append(shaped[previous:])
    return np.concatenate(parts).astype(audio.dtype), placements


def silent_run(audio: np.ndarray, start: float, end: float, floor_db: float,
               sr: int = config.VOICE_SAMPLE_RATE) -> tuple[int, int] | None:
    """S1: the longest stretch of 10 ms windows below `floor_db` (dB re full scale) inside
    [start, end) samples, as (first sample, end sample); None when there is none. Only real silence
    is ever lengthened or shortened, never speech."""
    width = max(1, int(round(0.010 * sr)))
    a, b = max(0, int(round(start))), min(len(audio), int(round(end)))
    best, run_start = None, None
    for w in range(a, b - width + 1, width):
        level = 20.0 * np.log10(np.sqrt(np.mean(np.square(audio[w:w + width], dtype=np.float64))) + 1e-12)
        if level < floor_db:
            run_start = w if run_start is None else run_start
            if best is None or (w + width - run_start) > (best[1] - best[0]):
                best = (run_start, w + width)
        else:
            run_start = None
    return best


def splice(audio: np.ndarray, edits, sr: int = config.VOICE_SAMPLE_RATE,
           tau: float = config.VOICE_FADE_SECONDS):
    """Insert or remove silence at sample positions of `audio`: `edits` is (position, seconds), positive
    seconds inserted (with `insert_silences`' continuous-depth fades), negative seconds removed, centred on
    the position (only ever inside a `silent_run`, so no fade is needed). Returns (audio, placements) in
    the shape `token_marks` reads, a removal's `samples` negative."""
    if not edits:
        return audio, []
    n_fade = int(round(tau * sr))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n_fade))
    gain = np.ones(len(audio))
    for position, seconds in edits:
        if seconds <= 0:
            continue
        c = int(round(position))
        depth = 1.0 - np.exp(-seconds / tau)
        lo = max(0, c - n_fade)
        gain[lo:c] *= 1.0 - depth * ramp[n_fade - (c - lo):]
        hi = min(len(audio), c + n_fade)
        gain[c:hi] *= 1.0 - depth * ramp[::-1][:hi - c]
    shaped = audio * gain
    parts, placements, previous, length = [], [], 0, 0
    for position, seconds in sorted(edits):
        n = int(round(abs(seconds) * sr))
        c = int(round(position)) if seconds > 0 else max(previous, int(round(position)) - n // 2)
        parts.append(shaped[previous:c])
        length += c - previous
        if seconds > 0:
            parts.append(np.zeros(n, dtype=audio.dtype))
            placements.append({"at_output_sample": length, "samples": n, "seconds": float(seconds),
                               "fade_depth": float(1.0 - np.exp(-seconds / tau))})
            length += n
            previous = c
        else:
            n = min(n, len(audio) - c)
            placements.append({"at_output_sample": length, "samples": -n, "seconds": float(seconds), "fade_depth": 0.0})
            previous = c + n
    parts.append(shaped[previous:])
    return np.concatenate(parts).astype(audio.dtype), placements


def schedule(n_ids, is_space, is_punct, word_of, words,
             frame_seconds: float = config.VOICE_FRAME_SECONDS,
             span: float = config.VOICE_PRE_PAUSAL_SPAN):
    """Per-id duration multiplier, per-id added frames, and hesitation slots.

    Returns (multipliers, extra_frames, pauses), where each pause is
    (slot id, slot is a space, seconds) for the gap BEFORE a word.
    """
    mult = np.ones(n_ids)
    extra = np.zeros(n_ids)
    pauses = []
    if words is None:
        return mult, extra, pauses

    centres = []
    for wi, w in enumerate(words):
        ids = [k for k in range(n_ids) if word_of[k] == wi and not is_space[k]]
        if ids:
            centres.append((float(np.mean(ids)), float(np.log(w.duration_multiplier))))
    if centres:
        mult = np.exp(np.interp(np.arange(n_ids), [c[0] for c in centres], [c[1] for c in centres]))

    for wi, w in enumerate(words):
        if w.pre_pausal_seconds > 0.0:
            ids = [k for k in range(n_ids) if word_of[k] == wi and not is_space[k] and not is_punct[k]]
            if ids:
                distance = np.arange(len(ids))[::-1].astype(float)          # 0 at the word's end
                weight = np.exp(-distance / span)
                extra[ids] += (w.pre_pausal_seconds / frame_seconds) * weight / weight.sum()
        if w.hesitation_seconds > 0.0:
            first = next((k for k in range(n_ids) if word_of[k] == wi and not is_space[k]), None)
            if first is None or first == 0:
                continue
            spaces = [k for k in range(first) if is_space[k] and word_of[k] == wi]
            if spaces:
                pauses.append((spaces[-1], True, w.hesitation_seconds))
            else:
                pauses.append((first - 1, False, w.hesitation_seconds))
    return mult, extra, pauses


def token_marks(bounds, samples_per_frame: float, placements, id_token, token_end,
                rate: int = config.VOICE_SAMPLE_RATE) -> list[tuple[float, int]]:
    """When each spoken token's sound ENDS in the rendered audio, and where it ends in the text.

    `bounds`: per-id frame boundaries including the leading and trailing pad (`boundaries`).
    `placements`: the silences `insert_silences` added, in OUTPUT samples. `id_token[k]`: the
    token the k-th id belongs to; `token_end[t]`: the character offset where token t ends in the
    text. Returns (end in seconds, end character) per token that has sound, in order — what
    `spoken_prefix` reads. Pure arithmetic on the render's own timing; nothing is estimated.
    """
    inserted, consumed = [], 0
    for p in sorted(placements, key=lambda q: q["at_output_sample"]):
        inserted.append((p["at_output_sample"] - consumed, p["samples"]))   # where it was, before
        consumed += p["samples"]
    last_id = {}
    for k, t in enumerate(id_token):
        last_id[t] = k
    marks = []
    for t in sorted(last_id):
        original = bounds[last_id[t] + 2] * samples_per_frame              # +1 pad, +1 for the end
        shifted = original + sum(n for at, n in inserted if at <= original)
        marks.append((shifted / rate, token_end[t]))
    return marks


def spoken_prefix(text: str, marks, played_seconds: float) -> str:
    """Her reply as far as she actually said it: every word whose sound had fully played by the
    time she was cut off (LISTEN-C storage, 2026-10-22). Nothing when none had."""
    ends = [end_char for end_seconds, end_char in marks if end_seconds <= played_seconds + 1e-9]
    return text[:max(ends)].rstrip() if ends else ""
