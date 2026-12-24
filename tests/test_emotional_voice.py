"""Her emotional voice, P1 / R1 / S1 (the lead approved the plan 2026-12-14; built 2026-12-19 with every
strength UNSET). Stub tier, no voice model: the maps, the silence edit, the melody widening.

* every map is exactly 1.0 (no change) while its strength is unset, and at 0 on its axis;
* set, each is continuous and moves the way the plan says; the pleasure map has no built-in direction;
* a value outside the readout cube is refused, never clamped;
* S1 touches only silence, and when-each-word-ends stays exact after silence is added or removed;
* R1 scales the melody around its own average and leaves unvoiced frames exactly as predicted.
"""

import numpy as np
import pytest

from nyrel import config
from nyrel.voice import delivery, timing


@pytest.mark.parametrize("fn", [delivery.arousal_pace, delivery.arousal_range, delivery.pleasure_pause])
def test_unset_means_no_change_at_all(fn):
    for value in (-1.0, -0.37, 0.0, 0.5, 1.0):
        assert fn(value) == 1.0


def test_set_maps_are_continuous_and_move_as_planned():
    xs = np.linspace(-1, 1, 21)
    pace = [delivery.arousal_pace(x, gain=0.3) for x in xs]
    spread = [delivery.arousal_range(x, gain=0.5) for x in xs]
    assert all(a > b for a, b in zip(pace, pace[1:]))         # higher arousal: shorter sounds (faster)
    assert all(a < b for a, b in zip(spread, spread[1:]))     # higher arousal: livelier melody
    assert delivery.arousal_pace(0.0, gain=0.3) == 1.0 and delivery.arousal_range(0.0, gain=0.5) == 1.0
    assert len(set(np.round(pace, 9))) == 21                  # 21 steps, 21 different values: no dead zone
    longer = delivery.pleasure_pause(0.5, gain=-0.4)          # the direction is the gain's sign, nobody else's
    shorter = delivery.pleasure_pause(0.5, gain=0.4)
    assert longer > 1.0 > shorter


@pytest.mark.parametrize("fn", [delivery.arousal_pace, delivery.arousal_range, delivery.pleasure_pause])
def test_outside_the_cube_is_refused(fn):
    with pytest.raises(ValueError):
        fn(config.PAD_AXIS_MAX + 0.01, 0.3)


def tone_with_gap(sr=24000):
    t = np.arange(int(0.3 * sr)) / sr
    tone = 0.3 * np.sin(2 * np.pi * 220 * t)
    return np.concatenate([tone, np.zeros(int(0.2 * sr)), tone]).astype(np.float32)


def test_the_silent_run_is_the_gap_and_never_speech():
    audio = tone_with_gap()
    run = timing.silent_run(audio, 0, len(audio), floor_db=-60.0)
    assert run is not None
    assert abs(run[0] - 7200) <= 240 and abs(run[1] - 12000) <= 240
    assert timing.silent_run(audio, 0, 7000, floor_db=-60.0) is None


def test_removing_and_adding_silence_keeps_word_ends_exact():
    audio = tone_with_gap()
    centre = 9600
    shorter, placed = timing.splice(audio, [(centre, -0.1)])
    assert len(shorter) == len(audio) - 2400
    assert np.array_equal(shorter[:8400], audio[:8400]) and np.array_equal(shorter[8400:], audio[10800:])
    longer, placed_more = timing.splice(audio, [(centre, 0.1)])
    assert len(longer) == len(audio) + 2400
    # One token ends in the first tone, one in the second: only the second moves, by exactly the edit.
    bounds = np.array([0.0, 7200.0, 19200.0, 19200.0])
    for placements, shift in ((placed, -2400), (placed_more, 2400)):
        marks = timing.token_marks(bounds, 1.0, placements, [0, 1], [5, 11])
        assert marks[0][0] == pytest.approx(19200.0 / 24000 + shift / 24000)
        assert marks[0][1] == 5


def test_r1_widens_the_melody_around_its_own_average_only_where_voiced():
    torch = pytest.importorskip("torch")
    from nyrel.voice.kokoro import _widen

    f0 = torch.tensor([[0.0, 200.0, 220.0, 180.0, 0.0, 210.0]])
    same = _widen(f0, 1.0, torch)
    assert torch.allclose(same, f0)
    wide = _widen(f0, 2.0, torch)
    assert wide[0, 0] == 0 and wide[0, 4] == 0                 # unvoiced frames untouched
    logs = torch.log(f0[0, [1, 2, 3, 5]])
    centre = logs.mean()
    assert torch.allclose(torch.log(wide[0, [1, 2, 3, 5]]), centre + 2 * (logs - centre), atol=1e-5)


def test_r1_keeps_her_average_pitch_when_unvoiced_frames_sit_just_above_zero():
    torch = pytest.importorskip("torch")
    from nyrel.voice.kokoro import _widen

    # Kokoro's own shape: unvoiced frames slightly positive, voiced ones at speech pitch.
    # Voiced frames are most of the positive ones, as measured (405 of 450 in the sweep sentence).
    f0 = torch.tensor([[3.0, 12.0, 180.0, 200.0, 220.0, 190.0, 170.0, 21.0]])
    wide = _widen(f0, 2.0, torch)
    assert torch.equal(wide[0, [0, 1, 7]], f0[0, [0, 1, 7]])                # left exactly as predicted
    voiced = f0[0, 2:7]
    assert abs(float(torch.log(wide[0, 2:7]).mean() - torch.log(voiced).mean())) < 1e-5   # average kept
