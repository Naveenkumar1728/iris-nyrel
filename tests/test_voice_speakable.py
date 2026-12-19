"""V1, V5, V6 (the lead, 2026-12-10): her whole reply is voiced, and the text itself never changes.

The first half is pure (no engine). The second half uses the real pronunciation front end and voice
and is skipped where they are not installed. Texts are synthetic placeholders.
"""

import json

import numpy as np
import pytest

from nyrel.voice import speakable, timing


# ── V5: emphasis marks, removed for the voice only ──────────────────────────

@pytest.mark.parametrize("text, clean", [
    ("I *do* like it", "I do like it"),
    ("**Bold** and ***both***", "Bold and both"),
    ("_soft_ and __strong__", "soft and strong"),
    ("cut **mid word", "cut mid word"),                       # a reply can stop inside an emphasis
    ("2 * 3 is 6, 2*3 too", "2 * 3 is 6, 2*3 too"),          # arithmetic is not emphasis
    ("a snake_case_name", "a snake_case_name"),
    ("nothing here", "nothing here"),
])
def test_only_emphasis_marks_are_removed(text, clean):
    assert speakable.without_emphasis(text)[0] == clean


def test_every_kept_character_knows_where_it_was():
    text = "I *do* like **that** one"
    clean, origin = speakable.without_emphasis(text)
    assert len(origin) == len(clean) + 1 and origin[-1] == len(text)
    assert all(text[origin[i]] == c for i, c in enumerate(clean))


# ── V1: sentence by sentence ────────────────────────────────────────────────

def count(text):
    return len(text)


def spans(text, limit=510):
    return [text[a:b] for a, b in speakable.pieces(text, count, limit)]


def test_one_piece_per_sentence():
    assert spans("Hello there! How are you? I am fine.\n\nA new line") == [
        "Hello there!", "How are you?", "I am fine.", "A new line"]


def test_decimals_initials_and_titles_do_not_end_a_sentence():
    assert spans("It is 3.5 now. Dr. Smith, e.g. him, met J. Doe.") == [
        "It is 3.5 now.", "Dr. Smith, e.g. him, met J. Doe."]


def test_a_closing_quote_stays_with_its_sentence():
    assert spans('She said "stop." Then it went on.') == ['She said "stop."', "Then it went on."]


def test_a_long_sentence_splits_at_clauses_then_words_then_anywhere():
    clauses = "one two three, four five six, seven eight nine, ten eleven twelve."
    parts = spans(clauses, 40)
    assert len(parts) > 1 and all(len(p) <= 40 for p in parts)
    assert all(p[-1] in ",." for p in parts)                  # cut at commas while there are commas
    words = spans("alpha beta gamma delta epsilon zeta eta theta", 20)
    assert all(len(p) <= 20 for p in words) and " ".join(words) == "alpha beta gamma delta epsilon zeta eta theta"
    assert "".join(spans("x" * 100, 30)) == "x" * 100          # nothing is ever too long to voice


def test_no_piece_loses_a_character_that_is_not_a_space():
    text = "One, two; three. Four! \U0001f60a Five… six\n- seven: eight (nine). ten"
    for limit in (510, 12, 3, 1):
        assert "".join("".join(spans(text, limit)).split()) == "".join(text.split())


# ── with the real front end ─────────────────────────────────────────────────

@pytest.fixture(scope="module")
def made(tmp_path_factory):
    pytest.importorskip("misaki")
    from nyrel.voice.kokoro import KokoroVoice
    log = tmp_path_factory.mktemp("voice") / "spelled.jsonl"
    return KokoroVoice(spelled_log=log), log


SEED = 20260914
PLAIN = "The placeholder sentence waits here, and then it carries on to the end."


def test_a_word_with_no_pronunciation_is_spelled_letter_by_letter(made):
    voice, _ = made
    phonemes = voice.sequence("It was Zqvbraxel today.")[0]
    assert voice.g2p.lexicon.get_NNP("Zqvbraxel")[0] in phonemes


@pytest.mark.parametrize("text, kept", [("Zqvbraxel's here.", "z hˈɪɹ"), ("A Zqvbraxel-made thing.", "mˌAd")])
def test_an_unknown_word_inside_a_compound_is_not_dropped(made, text, kept):
    """Before V6, the old check let these through and the unknown half was silently missing."""
    voice, _ = made
    phonemes = voice.sequence(text)[0]
    assert voice.g2p.lexicon.get_NNP("Zqvbraxel")[0][:-1] in phonemes
    assert kept in phonemes


def test_accented_letters_are_spelled_by_their_base_letters(made):
    voice, _ = made
    assert voice.g2p.lexicon.get_NNP("cafe")[0] in voice.sequence("a café here")[0]


def test_a_plain_single_sentence_is_voiced_exactly_as_before(made):
    voice, _ = made
    voice._torch.manual_seed(SEED)
    audio, marks = voice.render_marked(PLAIN)
    voice._torch.manual_seed(SEED)
    reference, info = voice.render(PLAIN, return_info=True)
    assert np.array_equal(audio, reference)
    assert marks == timing.token_marks(info["bounds"], info["samples_per_frame"], info["pauses"],
                                       info["id_token"], info["token_end"])


LONG = ("I *do* like **Zqvbraxel**! \U0001f60a It waits, and it carries on, " +
        "and the long road goes past the hill and over the river, " * 14 + "until the end. Then it stops.")


def test_a_long_marked_up_reply_is_voiced_whole_and_the_cut_point_is_found(made):
    voice, log = made
    with pytest.raises(Exception):
        voice.sequence(LONG)                                   # one utterance cannot hold it
    audio, marks = voice.render_marked(LONG)
    seconds = len(audio) / 24000
    ends, chars = [s for s, _ in marks], [c for _, c in marks]
    assert ends == sorted(ends) and chars == sorted(chars) and ends[-1] <= seconds + 1e-6
    assert timing.spoken_prefix(LONG, marks, seconds) == LONG   # all played: all of it, word for word
    assert timing.spoken_prefix(LONG, marks, 0.0) == ""
    for played in np.linspace(0, seconds, 40):
        said = timing.spoken_prefix(LONG, marks, float(played))
        assert LONG.startswith(said)                           # what finish_turn requires
        rest = LONG[len(said):]
        assert not (said and rest and said[-1].isalnum() and rest[0].isalnum())   # whole words only


def test_spelled_words_are_logged_once_per_time_spoken(made):
    voice, log = made
    log.unlink(missing_ok=True)
    voice.render_marked("Hello Zqvbraxel. Bye now.")
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [e["word"] for e in entries] == ["Zqvbraxel"] and entries[0]["letters_unspoken"] == ""


def test_a_failing_log_never_stops_her_voice(made, tmp_path, monkeypatch):
    voice, _ = made
    monkeypatch.setattr(voice, "spelled_log", tmp_path)        # a folder: it cannot be opened as a file
    audio, marks = voice.render_marked("Hello Zqvbraxel.")
    assert len(audio) and marks


def test_a_reply_with_no_sound_is_not_refused(made):
    voice, _ = made
    audio, marks = voice.render_marked("\U0001f60a")
    assert marks == [] and len(audio) > 0
