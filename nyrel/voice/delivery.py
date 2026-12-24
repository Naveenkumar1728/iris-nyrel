"""Delivery controls from what the model generated and how sure it was (§14, and beyond it).

Pure numpy, no engine import.

**Within-utterance variation is a design addition beyond §14.** §14 v1 fixes every
delivery parameter for a whole utterance, which reads as TTS whatever values are
chosen. Pace and hesitation here vary within the utterance, driven by the language
model's own per-token confidence while it generated the reply -- earned, not
authored. The measurement behind every choice below is in `artifacts/voice_v6/`.

  surprisal  -log p(chosen token), nats: how unexpected the word said was.
  entropy    H of the whole next-token distribution, nats: how undecided the model
             was at that point, independent of what it chose.

  * PACE <- word surprisal, CENTRED on the utterance's own mean. Zero-mean within
    the utterance, so it never moves the mean pace §14 gives arousal. Raw nats,
    not standardised: this model is near-certain on most tokens (median surprisal
    ~0), and dividing by a small spread blows single words up several-fold; a gain
    "per nat" is also the unit a corpus regression produces.
  * HESITATION before a word <- VOICE_K_PAUSE * H^2 at the word's first token. Zero
    when the model was certain; convex, because a linear form put pauses before 21
    of 26 words in a real reply. These are hesitation pauses at positions that had
    none; §14's pause length (pleasure) still owns the syntactic pauses at
    punctuation.
  * PRE-PAUSAL LENGTHENING of a word <- VOICE_PRE_PAUSAL_RATIO * the hesitation
    AFTER it. The lead heard v6's hesitations as "the voice cutting off, like a
    signal dropping, then continuing": the word before the gap ended at full speed
    and stopped. People slow into a pause. `timing.schedule` places the lengthening
    on the word's final phonemes.

**Dominance <- pitch level, inside the engine.** v5 put dominance on OneCore's
AudioPitch, and the lead heard every pitched-DOWN file as robotic or rough. Kokoro
scales its predicted F0 before the vocoder, and the lead heard its -2 semitone render
as fine -- that listening judgement is the whole basis for the choice. **The
mechanism is NOT known.** Formant stretching was the working explanation for
OneCore's roughness; render_v7 measured it and found neither engine's formants move
with pitch (log-formant on log-F0 slope ~0 for both), while harmonics-to-noise ratio
falls as pitch drops in both. So nothing here claims to know why Kokoro survives the
change and OneCore did not. Filler rate is NOT layered on
here: an inserted "um" is a hand-written token in a spoken position, the same
objection that deferred the thinking-gap filler.

**No threshold, no band.** Every map below is continuous in its input everywhere.

**PROVISIONAL AND UNDERIVED -- every constant this module reads.** VOICE_K_PACE,
VOICE_K_PAUSE and the exponent, VOICE_PRE_PAUSAL_RATIO, VOICE_PRE_PAUSAL_SPAN,
VOICE_DOMINANCE_SEMITONES and the SIGN of the dominance map were chosen for listening
tests. What would derive them is recorded in `nyrel.config` beside each.

**Where this becomes discrete.** The confidence signal is per model token and is
applied per WORD, the smallest unit the model's tokenizer and a TTS text front end
share; within a word the engine interpolates across phonemes, so pace does not step
at word boundaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from nyrel import config


@dataclass(frozen=True)
class Word:
    text: str
    start: int                  # character offsets within the spoken text
    end: int
    surprisal: float            # sum of -log p over the word's tokens (nats)
    onset_entropy: float        # entropy at the word's first token (nats)
    duration_multiplier: float
    hesitation_seconds: float   # silence BEFORE this word
    pre_pausal_seconds: float   # lengthening of this word's END, from the hesitation after it


def _token_spans(tokens: list[str]) -> list[tuple[int, int]]:
    spans, at = [], 0
    for piece in tokens:
        spans.append((at, at + len(piece)))
        at += len(piece)
    return spans


def words_from_trace(trace: dict, k_pace: float = None, k_pause: float = None,
                     pre_pausal_ratio: float = None) -> list[Word]:
    """Aggregate a generation trace onto the words of its spoken text.

    `trace` carries `reply`, `spoken_text` (after seam validation), `tokens`,
    `logprob_chosen` and `entropy_nats`, one entry per generated token. A trace that
    does not match its text is refused: a guessed alignment would put one word's
    confidence on another.
    """
    k_pace = config.VOICE_K_PACE if k_pace is None else k_pace
    k_pause = config.VOICE_K_PAUSE if k_pause is None else k_pause
    ratio = config.VOICE_PRE_PAUSAL_RATIO if pre_pausal_ratio is None else pre_pausal_ratio

    reply, spoken, tokens = trace["reply"], trace["spoken_text"], trace["tokens"]
    if not (len(tokens) == len(trace["logprob_chosen"]) == len(trace["entropy_nats"])):
        raise ValueError("trace arrays differ in length; refusing to pair confidences with tokens")
    offset = reply.find(spoken)
    if offset < 0:
        raise ValueError("spoken text is not a substring of the reply; refusing to guess an alignment")
    spans = _token_spans(tokens)
    if not spans or spans[-1][1] != len(reply):
        raise ValueError("tokens do not concatenate to the reply; the signal cannot be placed on the text")

    raw = []
    for match in re.finditer(r"\S+", spoken):
        a, b = match.start() + offset, match.end() + offset
        inside = [i for i, (s, e) in enumerate(spans) if s < b and e > a]
        if not inside:
            raise ValueError(f"word {match.group()!r} overlaps no generated token")
        raw.append((match.group(), match.start(), match.end(),
                    float(-sum(trace["logprob_chosen"][i] for i in inside)),
                    float(trace["entropy_nats"][inside[0]])))
    if not raw:
        return []

    mean_surprisal = float(np.mean([r[3] for r in raw]))
    hesitation = [float(k_pause * r[4] ** 2) if i else 0.0 for i, r in enumerate(raw)]
    return [
        Word(text=t, start=s, end=e, surprisal=su, onset_entropy=en,
             duration_multiplier=float(np.exp(k_pace * (su - mean_surprisal))),
             hesitation_seconds=hesitation[i],
             pre_pausal_seconds=float(ratio * hesitation[i + 1]) if i + 1 < len(raw) else 0.0)
        for i, (t, s, e, su, en) in enumerate(raw)
    ]


def words_from_reasoned(reasoned) -> list[Word] | None:
    """Delivery words for a validated reply, or None when its generation carried no trace.

    None renders with no within-utterance variation, which is the honest delivery for a
    reply whose confidence was never read (Ollama) or whose trace was refused.
    """
    trace = getattr(reasoned, "trace", None)
    if trace is None:
        return None
    return words_from_trace(trace.as_delivery_input(reasoned.text))


def flat(words: list[Word]) -> list[Word]:
    """The same words with every delivery variation off."""
    return [Word(w.text, w.start, w.end, w.surprisal, w.onset_entropy, 1.0, 0.0, 0.0) for w in words]


def _in_cube(name: str, value: float) -> float:
    if not -config.PAD_AXIS_MAX <= value <= config.PAD_AXIS_MAX:
        raise ValueError(
            f"{name} {value} outside the readout cube; refused rather than clamped, "
            f"because a clamped value would voice a scale error as an extreme state")
    return float(value)


def arousal_pace(arousal: float, gain: float | None = None) -> float:
    """P1 (the lead, 2026-12-14; built 2026-12-19): one duration factor for every sound of the
    utterance, exp(-gain * arousal). Higher arousal, faster speech. 1.0 exactly at arousal 0 and
    while the gain is UNSET (None): the strength waits for the sweep and the lead's listening."""
    gain = config.VOICE_AROUSAL_PACE if gain is None else gain
    arousal = _in_cube("arousal", arousal)
    return 1.0 if gain is None else float(np.exp(-gain * arousal))


def arousal_range(arousal: float, gain: float | None = None) -> float:
    """R1: how much Kokoro's own melody moves around its average, exp(gain * arousal) times its
    own excursion (in log F0, voiced frames only). Higher arousal, livelier. 1.0 at arousal 0 and
    while the gain is unset."""
    gain = config.VOICE_AROUSAL_PITCH_RANGE if gain is None else gain
    arousal = _in_cube("arousal", arousal)
    return 1.0 if gain is None else float(np.exp(gain * arousal))


def pleasure_pause(pleasure: float, gain: float | None = None) -> float:
    """S1: the factor on the silence Kokoro itself makes at punctuation, exp(-gain * pleasure).
    The DIRECTION (the gain's sign) is the lead's, by blind listening; nothing here assumes it.
    1.0 at pleasure 0 and while the gain is unset."""
    gain = config.VOICE_PLEASURE_PAUSE if gain is None else gain
    pleasure = _in_cube("pleasure", pleasure)
    return 1.0 if gain is None else float(np.exp(-gain * pleasure))


def dominance_semitones(dominance: float) -> float:
    """Pitch offset for a dominance value. Refused, never clamped, outside the readout cube."""
    if not -config.PAD_AXIS_MAX <= dominance <= config.PAD_AXIS_MAX:
        raise ValueError(
            f"dominance {dominance} outside the readout cube; refused rather than clamped, "
            f"because a clamped value would voice a scale error as an extreme state")
    return -config.VOICE_DOMINANCE_SEMITONES * dominance
