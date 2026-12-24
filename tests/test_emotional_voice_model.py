"""Her emotional voice on the real Kokoro (model tier): with every strength UNSET, as production ships it,
her voice is byte-identical whatever her arousal and pleasure; set, each effect does what it says."""

import math

import numpy as np
import pytest

from nyrel import config

pytestmark = pytest.mark.model

TEXT = "Well, I was thinking about what you said earlier, and honestly, I'm not sure."


@pytest.fixture(scope="module")
def voice():
    from nyrel.voice.kokoro import KokoroVoice

    return KokoroVoice()


def test_unset_strengths_change_nothing(voice):
    base = voice.render(TEXT, seed=5)
    for arousal, pleasure in ((0.53, -0.2), (-0.19, 0.58), (1.0, -1.0)):
        assert np.array_equal(voice.render(TEXT, seed=5, arousal=arousal, pleasure=pleasure), base)


def test_set_strengths_do_what_they_say(voice, monkeypatch):
    base, info = voice.render(TEXT, seed=5, return_info=True)
    monkeypatch.setattr(config, "VOICE_AROUSAL_PACE", math.log(2.0))
    faster = voice.render(TEXT, seed=5, arousal=1.0)
    assert 0.45 < len(faster) / len(base) < 0.6                       # every sound at half length
    monkeypatch.setattr(config, "VOICE_AROUSAL_PACE", None)
    monkeypatch.setattr(config, "VOICE_SILENCE_FLOOR_DB", -142.3)
    monkeypatch.setattr(config, "VOICE_PLEASURE_PAUSE", -math.log(2.0))
    longer, more = voice.render(TEXT, seed=5, pleasure=1.0, return_info=True)
    added = sum(p["samples"] for p in more["pauses"])
    assert added > 0 and len(longer) - len(base) == added            # only silence was added
