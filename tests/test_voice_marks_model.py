"""Her real voice's word timing (model tier): what `finish_turn` stores when he cuts her off rests on
it (the lead's decision of 2026-10-22). Loads Kokoro."""

import pytest

from nyrel import config
from nyrel.voice import timing

pytestmark = pytest.mark.model

TEXT = "Oh hello there, my friend. The sea was calm today."


@pytest.fixture(scope="module")
def rendered():
    from nyrel.voice.kokoro import KokoroVoice
    return KokoroVoice().render_marked(TEXT, dominance=0.0)


def test_every_word_ends_after_the_one_before_and_inside_the_audio(rendered):
    audio, marks = rendered
    seconds = len(audio) / config.VOICE_SAMPLE_RATE
    ends = [s for s, _ in marks]
    assert ends == sorted(ends) and 0.0 < ends[0] and ends[-1] <= seconds + 1e-6
    assert [c for _, c in marks] == sorted(c for _, c in marks)


def test_all_of_it_played_is_all_of_it_said_and_part_of_it_is_whole_words_only(rendered):
    audio, marks = rendered
    seconds = len(audio) / config.VOICE_SAMPLE_RATE
    assert timing.spoken_prefix(TEXT, marks, seconds) == TEXT
    half = timing.spoken_prefix(TEXT, marks, seconds / 2)
    assert TEXT.startswith(half) and 0 < len(half) < len(TEXT)
    assert half == TEXT[:len(half)] and (len(half) == len(TEXT) or not TEXT[len(half)].isalnum())
    assert timing.spoken_prefix(TEXT, marks, 0.0) == ""
