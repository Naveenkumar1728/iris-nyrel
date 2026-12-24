"""Kokoro as the voice engine: pace and pitch inside the model, hesitation as silence.

Kokoro (StyleTTS2 architecture) predicts, in order, a fractional duration per phoneme id,
an F0 curve and an energy curve per frame, and only then runs the vocoder, whose harmonic
source is driven by that F0 curve. `render` is `KModel.forward_with_tokens` with the
delivery controls inserted at those tensors:

  * per-phoneme duration: pace multipliers and pre-pausal lengthening
    (`timing.schedule`), laid out by the fractional-boundary alignment
    (`timing.alignment(soft=True)`);
  * F0: dominance's pitch offset, scaled before the vocoder. In-model rather than after
    synthesis by the lead's ruling (post-synthesis processing was heard "like someone
    speaking through a pipe"). Why the in-model change sounds natural is not established:
    measured, neither Kokoro's nor OneCore's formants move with pitch;
  * after decoding: hesitation silences (`timing.insert_silences`), because extra frames in
    the gap itself were measured to render as a drawl at speech level.

With every control neutral and hard alignment, `render` is byte-identical to the model's
own forward under the same seed (`fidelity`).

**GPL-free, by the lead's ruling.** The model definition is vendored in `_kokoro/`
(Apache-2.0; see its NOTICE) and the `kokoro` package is not installed: its __init__
imports phonemizer and espeak-ng (GPL-3.0) at load time. Text goes through misaki's English
G2P directly, with NO espeak fallback. misaki's lexicons pronounced every one of 3,773
words across 535 sentences without the fallback; a word they cannot pronounce is spoken
letter by letter by misaki's own rule for initials, and logged (`_spell`). misaki imports `num2words` for numbers; that name resolves to the in-repo
`nyrel.voice.numbers` (the lead's ruling D-LIC, 2026-10-19), which says exactly what num2words
(LGPL-2.1, now removed) said on 8,640 recorded cases.

**Seeded wherever a comparison depends on it.** Kokoro's vocoder draws random numbers on
every call (random initial harmonic phase, additive noise), so unseeded renders of one
input differ. Production speech need not be seeded; any comparison must be.

**Her whole reply is voiced (the lead, 2026-12-10).** `render_marked`, which the live loop calls,
voices it sentence by sentence (V1), without markdown emphasis marks (V5), spelling unknown words
(V6). Her text is never changed: the marks it returns point into the reply as she wrote it. Before
this, a name or a long reply was refused, and a refused reply was stored as nothing said.

**Refusals.** One utterance (`render`) over the model's 510-phoneme context, a voice outside the
lead's ruling, and a dominance value outside the readout cube.
"""

from __future__ import annotations

import json
import logging
import pathlib
import re
import time
import unicodedata

import numpy as np

from nyrel import config
from nyrel.voice import delivery, speakable, timing

LOG = logging.getLogger(__name__)

_CONFIG = pathlib.Path(__file__).parent / "_kokoro" / "config.json"
"""Kokoro-82M's own config.json, vendored beside the model definition it configures.

hexgrad/Kokoro-82M is Apache-2.0 (stated on the model page, verified 2026-09-22), so this
stays inside the GPL-free ruling."""


_INNER_APOSTROPHE = re.compile(r"(?<=\w)\u2019(?=\w)")


class VoiceError(ValueError):
    """A reply the voice layer refuses to speak."""


def _widen(f0, factor: float, torch):
    """R1: scale Kokoro's predicted melody around its own average, in log F0, over the frames it
    voices; unvoiced frames are left exactly as predicted.

    VOICED (mine, measured 2026-12-19): Kokoro predicts a positive F0 even where nothing is voiced
    (about -4 to 25 Hz there, against 100 to 285 Hz where it speaks, with almost nothing between). Counting
    every positive frame pulled the average down and RAISED her pitch as the melody widened (sweep's
    first run: median 125 -> 283 Hz). So a frame is voiced when it lies above one octave below the
    median of the positive frames: a rule relative to her own curve, with no Hz number in it. It rests on
    voiced frames being most of the positive ones (measured: 405 of 450 in the sweep sentence).
    The rule was mine; approved 2026-12-23 (planning session, delegated: sound-only; register V.10)."""
    positive = f0[f0 > 0]
    if positive.numel() == 0:
        return f0
    voiced = f0 > positive.median() / 2.0
    if not bool(voiced.any()):
        return f0
    logs = torch.log(torch.where(voiced, f0, torch.ones_like(f0)))
    centre = logs[voiced].mean()
    return torch.where(voiced, torch.exp(centre + (logs - centre) * factor), f0)


def _phoneme_string(tokens) -> str:
    """Kokoro's own rule for joining token phonemes (KPipeline.tokens_to_ps)."""
    return "".join((t.phonemes or "") + (" " if t.whitespace else "") for t in tokens).strip()


class KokoroVoice:
    def __init__(self, voice: str | None = None, repo_id: str | None = None,
                 spelled_log: pathlib.Path | None = config.VOICE_SPELLED_LOG_PATH):
        """`spelled_log`: where words spoken letter by letter are listed; None lists them nowhere."""
        chosen = voice or config.VOICE_KOKORO_VOICE
        if chosen not in config.VOICE_KOKORO_VOICES:
            raise VoiceError(f"voice {chosen!r} is outside the ruling {config.VOICE_KOKORO_VOICES}")
        import torch
        from huggingface_hub import hf_hub_download

        from nyrel.voice import numbers

        numbers.install()          # before misaki: its `from num2words import num2words` finds ours (D-LIC)
        from misaki import en

        from nyrel.voice._kokoro.model import KModel

        repo = repo_id or config.VOICE_KOKORO_REPO
        self._torch = torch
        self.voice = chosen
        # The config is vendored beside the model definition, so construction reads it from
        # disk instead of fetching it from Hugging Face on every startup. Measured before
        # vendoring: `No config provided, downloading from HF` plus an unauthenticated-request
        # warning on each `KokoroVoice()`, which put a network dependency on the voice's load
        # path. Byte-identical to the file the cache held (sha256 5abb01e2...), so the model is
        # constructed from exactly what it was constructed from before.
        self.model = KModel(repo_id=repo, config=str(_CONFIG)).eval()
        self.spelled_log = spelled_log
        self._spelled: list[dict] = []
        # The fallback is this class's own `_spell`, never misaki's espeak one (GPL).
        self.g2p = en.G2P(trf=False, british=False, fallback=self._spell, unk="")
        # V2: the ruled pronunciations, held as misaki holds its own (both the lower-case and the
        # capitalised form), so possessives, plurals and compounds follow its usual rules.
        golds = self.g2p.lexicon.golds
        golds.update(self.g2p.lexicon.grow_dictionary(config.VOICE_PRONUNCIATIONS))
        self.pack = torch.load(hf_hub_download(repo_id=repo, filename=f"voices/{chosen}.pt"), weights_only=True)

    # ── words with no pronunciation (V6) ────────────────────────────────────
    def _spell(self, token) -> tuple[str, int]:
        """misaki's hook for a word its lexicons do not hold. Only the unknown part is spelled: in
        "Naveen's" or "Nyrel-made" misaki hands over the whole compound, and its known parts are
        said as usual. (Without a hook those compounds lost the unknown half in silence: the check
        in `sequence` saw the known half's sound and passed.)

        A letter outside the Latin alphabet has no English letter name, so it cannot be said; the
        log entry lists such letters rather than hiding them."""
        parts = re.findall(r"['\u2019]?[^\W\d_]+|\d+(?:[.,]\d+)*", token.text or "")
        if not parts:
            return "", 1                                   # an emoji or a symbol: no word in it
        if len(parts) > 1:
            said = ""
            for part in parts:
                suffix = part[0] in "'\u2019" and said
                if suffix and part[1:].lower() == "s":
                    said = self.g2p.lexicon._s(said)       # misaki's own rule: /s/, /z/ or /ɪz/
                    continue
                phonemes = self.g2p(part)[0].strip()
                said += phonemes if suffix or not said else " " + phonemes
            return said.strip(), 1
        word = parts[0].lstrip("'\u2019")
        base = [c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c)]
        golds = self.g2p.lexicon.golds
        letters = [c for c in base if golds.get(c.upper())]
        self._spelled.append({"word": word, "letters_unspoken": "".join(c for c in base if c not in letters)})
        return (self.g2p.lexicon.get_NNP("".join(letters))[0] if letters else ""), 1

    def _log_spelled(self) -> None:
        if not self._spelled or self.spelled_log is None:
            return
        try:
            path = pathlib.Path(self.spelled_log)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                for entry in self._spelled:
                    handle.write(json.dumps({"time": time.time(), **entry}, ensure_ascii=False) + "\n")
        except OSError as error:                           # a list for later; never worth her voice
            LOG.warning("could not log spelled words %s: %s", self._spelled, error)

    def _tokens(self, text: str):
        """misaki's tokens. A curly apostrophe inside a word is handed over as a straight one, one
        character for one, so "that’ve" and "that've" sound the same and no position moves."""
        return self.g2p(_INNER_APOSTROPHE.sub("'", text))[1]

    # ── text -> phoneme ids, with each id's word ───────────────────────────
    def sequence(self, text: str, words=None, marks: bool = False):
        """Phonemes and ids of `text`. With `marks`, also which token each id belongs to and where
        each token ends in the text — what `render_marked` needs to say how far she got."""
        self._spelled = []
        tokens = self._tokens(text)
        chars, token_of, is_space = [], [], []
        for ti, t in enumerate(tokens):
            for c in (t.phonemes or ""):
                chars.append(c); token_of.append(ti); is_space.append(False)
            if t.whitespace:
                chars.append(" "); token_of.append(ti); is_space.append(True)
        while chars and chars[0] == " ":
            chars.pop(0); token_of.pop(0); is_space.pop(0)
        while chars and chars[-1] == " ":
            chars.pop(); token_of.pop(); is_space.pop()
        ps = "".join(chars)
        if ps != _phoneme_string(tokens):
            raise VoiceError("phoneme reconstruction diverged from Kokoro's own rule; refusing to render")
        if len(ps) > config.VOICE_PHONEMES_MAX:
            raise VoiceError(f"{len(ps)} phonemes exceeds Kokoro's {config.VOICE_PHONEMES_MAX}; refusing to "
                             f"truncate an utterance")

        plain, token_start, cursor = _INNER_APOSTROPHE.sub("'", text), [], 0
        for t in tokens:
            at = plain.find(t.text, cursor) if t.text else -1
            if at < 0:
                at = cursor
            token_start.append(at)
            cursor = at + len(t.text or "")

        vocab = self.model.vocab
        kept = [i for i, c in enumerate(chars) if vocab.get(c) is not None]
        ids = [vocab[chars[i]] for i in kept]
        word_of = None
        if words is not None:
            def word_at(pos):
                return next((wi for wi, w in enumerate(words) if pos < w.end), len(words) - 1)
            word_of = []
            for i in kept:
                ti = token_of[i]
                if is_space[i]:
                    ti = min(ti + 1, len(tokens) - 1)     # a space belongs to the word it precedes
                word_of.append(word_at(token_start[ti]))
        out = (ps, ids, [is_space[i] for i in kept], [chars[i] in timing.PUNCTUATION for i in kept], word_of)
        if not marks:
            return out
        token_end = [token_start[k] + len(t.text or "") for k, t in enumerate(tokens)]
        return out + ([token_of[i] for i in kept], token_end)

    # ── the forward pass, with the controls ─────────────────────────────────
    def predict(self, text: str, words=None, dominance: float = 0.0, soft: bool = True,
                seed: int | None = None, arousal: float = 0.0, pleasure: float = 0.0) -> dict:
        """Everything up to the vocoder: sequence, schedule, alignment, F0, energy.

        Split from `decode` so a listening experiment can alter the predicted prosody and
        still go through the real path; `render` is exactly predict then decode.
        """
        torch = self._torch
        semitones = delivery.dominance_semitones(dominance)
        pace = delivery.arousal_pace(arousal)                # P1: 1.0 while unset
        spread = delivery.arousal_range(arousal)             # R1: 1.0 while unset
        pause = delivery.pleasure_pause(pleasure)            # S1: 1.0 while unset
        with torch.no_grad():
            if seed is not None:
                torch.manual_seed(seed)
            ps, ids, is_space, is_punct, word_of, id_token, token_end = self.sequence(text, words, marks=True)
            self._log_spelled()
            ref_s = self.pack[len(ps) - 1]
            m = self.model
            input_ids = torch.LongTensor([[0, *ids, 0]])
            lengths = torch.full((1,), input_ids.shape[-1], dtype=torch.long)
            mask = torch.arange(lengths.max()).unsqueeze(0).expand(1, -1).type_as(lengths)
            mask = torch.gt(mask + 1, lengths.unsqueeze(1))
            bert_dur = m.bert(input_ids, attention_mask=(~mask).int())
            d_en = m.bert_encoder(bert_dur).transpose(-1, -2)
            s = ref_s[:, 128:]
            d = m.predictor.text_encoder(d_en, s, lengths, mask)
            x, _ = m.predictor.lstm(d)
            frac = torch.sigmoid(m.predictor.duration_proj(x)).sum(axis=-1).squeeze(0).double().numpy()

            mult, extra, pauses = timing.schedule(len(ids), is_space, is_punct, word_of, words)
            frac_ctl = frac.copy()
            frac_ctl[1:-1] = frac[1:-1] * mult + extra       # pads keep the model's own values
            if pace != 1.0:
                frac_ctl[1:-1] = frac_ctl[1:-1] * pace       # P1: every sound by the same factor

            A = torch.from_numpy(timing.alignment(frac_ctl, soft)).unsqueeze(0)
            en = d.transpose(-1, -2) @ A
            F0_pred, N_pred = m.predictor.F0Ntrain(en, s)
            if spread != 1.0:
                F0_pred = _widen(F0_pred, spread, torch)   # R1: her own melody, wider or flatter
            F0_pred = F0_pred * float(2.0 ** (semitones / 12.0))
            asr = m.text_encoder(input_ids, lengths, mask) @ A
        return {"ps": ps, "ids": ids, "is_space": is_space, "is_punct": is_punct, "word_of": word_of,
                "frac": frac, "frac_ctl": frac_ctl, "mult": mult, "extra": extra, "pauses": pauses,
                "soft": soft, "semitones": semitones, "pace": pace, "spread": spread, "pause": pause,
                "asr": asr, "F0": F0_pred, "N": N_pred,
                "style": ref_s[:, :128], "id_token": id_token, "token_end": token_end}

    def decode(self, p: dict, return_info: bool = False):
        torch = self._torch
        with torch.no_grad():
            audio = self.model.decoder(p["asr"], p["F0"], p["N"], p["style"]).squeeze().numpy()
        bounds, total = timing.boundaries(p["frac_ctl"], p["soft"])
        samples_per_frame = len(audio) / total
        cuts = []
        for slot, on_space, seconds in p["pauses"]:
            k = slot + 1                                     # +1 for the leading pad id
            at = (bounds[k] + bounds[k + 1]) / 2 if on_space else bounds[k + 1]
            cuts.append((at * samples_per_frame, seconds))
        pause, floor = p.get("pause", 1.0), config.VOICE_SILENCE_FLOOR_DB
        if pause != 1.0 and floor is not None:
            # S1: the silence Kokoro itself made at each punctuation mark, longer or shorter.
            for k, punct in enumerate(p["is_punct"]):
                if not punct:
                    continue
                run = timing.silent_run(audio, bounds[k + 1] * samples_per_frame,
                                        bounds[k + 2] * samples_per_frame, floor)
                if run is not None:
                    seconds = (pause - 1.0) * (run[1] - run[0]) / config.VOICE_SAMPLE_RATE
                    cuts.append(((run[0] + run[1]) / 2, seconds))
            audio, placements = timing.splice(audio, cuts)
        else:
            audio, placements = timing.insert_silences(audio, cuts)
        if not return_info:
            return audio
        return audio, {"phonemes": p["ps"], "n_ids": len(p["ids"]), "frames": int(total),
                       "samples_per_frame": float(samples_per_frame), "bounds": bounds.tolist(),
                       "word_of": p["word_of"], "is_space": p["is_space"], "is_punct": p["is_punct"],
                       "multipliers": p["mult"].tolist(), "extra_frames": p["extra"].tolist(),
                       "pauses": placements, "semitones": p["semitones"],
                       "id_token": p["id_token"], "token_end": p["token_end"],
                       "F0": p["F0"].squeeze().numpy(), "N": p["N"].squeeze().numpy()}

    def render(self, text: str, words=None, dominance: float = 0.0, soft: bool = True,
               seed: int | None = None, return_info: bool = False, arousal: float = 0.0,
               pleasure: float = 0.0):
        return self.decode(self.predict(text, words, dominance, soft, seed, arousal, pleasure), return_info)

    def render_marked(self, text: str, dominance: float = 0.0, arousal: float = 0.0, pleasure: float = 0.0):
        """Her voice, and for every token with sound, when it ENDS (seconds) and where it ends in
        `text` — so that when he cuts her off, what she actually said is known exactly
        (`timing.spoken_prefix`; the lead's decision of 2026-10-22).

        Voiced piece by piece (`speakable`), the pieces' audio joined end to end with nothing
        added between them: the only silence is what Kokoro itself puts around a sentence."""
        clean, origin = speakable.without_emphasis(text)
        audio, marks, samples = [], [], 0
        for a, b in self.spoken_pieces(clean):
            part, info = self.render(clean[a:b], dominance=dominance, return_info=True,
                                     arousal=arousal, pleasure=pleasure)
            for seconds, end in timing.token_marks(info["bounds"], info["samples_per_frame"], info["pauses"],
                                                   info["id_token"], info["token_end"]):
                marks.append((samples / config.VOICE_SAMPLE_RATE + seconds, origin[a + end]))
            audio.append(part)
            samples += len(part)
        return np.concatenate(audio), marks

    def spoken_pieces(self, clean: str) -> list[tuple[int, int]]:
        """Where each piece of `clean` starts and ends: the sentences, cut to fit the engine. A
        piece with no sound (an emoji on its own) is left out, unless nothing has any."""
        def phonemes(piece):
            return len(_phoneme_string(self._tokens(piece)))
        found = speakable.pieces(clean, phonemes, config.VOICE_PHONEMES_MAX)
        return [p for p in found if phonemes(clean[p[0]:p[1]])] or [(0, len(clean))]

    def fidelity(self, text: str, seed: int) -> dict:
        """The render path, neutral and hard-aligned, against the model's own forward."""
        torch = self._torch
        ps = self.sequence(text)[0]
        with torch.no_grad():
            torch.manual_seed(seed)
            reference = self.model(ps, self.pack[len(ps) - 1], 1.0).numpy()
        replica = self.render(text, soft=False, seed=seed)
        return {"identical": bool(reference.shape == replica.shape and np.array_equal(reference, replica)),
                "reference_samples": int(reference.shape[0]), "replica_samples": int(replica.shape[0])}
