"""V2 (the lead, 2026-12-13): three names said as he picked by ear, and "'ve" after words like "that".

The voice's word list only: nothing here changes her text. Skipped where misaki is not installed.
"""

import numpy as np
import pytest

pytest.importorskip("misaki")

from nyrel import config  # noqa: E402
from nyrel.voice import timing  # noqa: E402

PICKED = {"Naveen": "nəvˈin", "Nyrel": "nˈIɹəl", "Kumar": "kumˈɑɹ"}


@pytest.fixture(scope="module")
def voice():
    from nyrel.voice.kokoro import KokoroVoice
    return KokoroVoice(spelled_log=None)


def said(voice, text):
    phonemes = voice.sequence(text)[0]
    return phonemes, [entry["word"] for entry in voice._spelled]


def test_the_list_holds_only_what_was_ruled():
    assert set(config.VOICE_PRONUNCIATIONS) == {*PICKED, "'ve"}
    assert {k: config.VOICE_PRONUNCIATIONS[k] for k in PICKED} == PICKED


@pytest.mark.parametrize("name", PICKED)
@pytest.mark.parametrize("form", ["{}", "I know {} well.", "{}!", "\n\n{}", "It was {}, yes.", "**{}**", "a {}-made one"])
def test_each_name_is_said_as_picked_and_never_spelled(voice, name, form):
    from nyrel.voice import speakable
    phonemes, spelled = said(voice, speakable.without_emphasis(form.format(name))[0])
    assert PICKED[name] in phonemes and spelled == []


@pytest.mark.parametrize("text", ["Naveen's here.", "Naveen’s vision is"])
def test_a_possessive_is_the_name_and_z(voice, text):
    phonemes, spelled = said(voice, text)
    assert phonemes.startswith("nəvˈinz ") and spelled == []


@pytest.mark.parametrize("text", ["NAVEEN is here.", "naveen is here."])
def test_the_name_in_any_case_is_still_the_name(voice, text):
    phonemes, spelled = said(voice, text)
    assert "ˈin" in phonemes and spelled == []


@pytest.mark.parametrize("text, start", [("that've been", "ðæt"), ("that’ve been", "ðæt"), ("Naveen've been", "nəv")])
def test_ve_is_a_sound_not_two_letters(voice, text, start):
    phonemes, spelled = said(voice, text)
    first = phonemes.split(" ")[0]
    assert first.replace("ˈ", "").replace("ˌ", "").startswith(start) and first.endswith("əv") and spelled == []


def test_known_contractions_are_untouched(voice):
    assert said(voice, "I've been")[0].startswith("ˌIv ")
    assert said(voice, "they've been")[0].startswith("ðAv ")


def test_a_word_outside_the_list_is_still_spelled(voice):
    assert said(voice, "It was Zqvbraxel.")[1] == ["Zqvbraxel"]


def test_her_text_and_the_cut_point_are_unchanged(voice):
    text = "I was made by **Naveen**! That is Nyrel, and Naveen's work."
    audio, marks = voice.render_marked(text)
    seconds = len(audio) / config.VOICE_SAMPLE_RATE
    assert timing.spoken_prefix(text, marks, seconds) == text
    for played in np.linspace(0, seconds, 15):
        assert text.startswith(timing.spoken_prefix(text, marks, float(played)))
