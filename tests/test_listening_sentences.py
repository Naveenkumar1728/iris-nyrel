"""She starts speaking once her first TWO sentences are ready, while the rest is prepared (the lead,
2026-12-14: with one, a short first sentence was over before the second was ready).

Same words, only the timing changes: what is stored is still exactly what she said. The loop is
driven by hand with stand-ins, as in `test_listening.py`; the last test uses the real voice.
"""

import numpy as np
import pytest

from test_listening import FakeVoice, FakePlayback, feed, loop, result

REPLY = "The sea was calm. It rained at noon. Then we slept."


class SentenceVoice(FakeVoice):
    """The stand-in voice, with sentences; `fail_on` names one it cannot say, `during` runs while a
    given sentence is being prepared."""

    def __init__(self, fail_on=None, during=None):
        super().__init__()
        self.fail_on, self.during = fail_on, during or {}

    def spoken_pieces(self, clean):
        out, at = [], 0
        for sentence in clean.split(". "):
            end = min(at + len(sentence) + 1, len(clean))
            out.append((at, end))
            at = end + 1
        return out

    def render_marked(self, text, dominance=0.0, **_):
        if self.fail_on and self.fail_on in text:
            raise ValueError("this sentence failed")
        for key, action in self.during.items():
            if key in text:
                action()
        return super().render_marked(text, dominance)


def answering(voice, reply=REPLY):
    """The loop with her reply ready to be voiced."""
    lp, parts = loop(voice=voice)
    feed(lp, "..sss" + "." * 6)
    parts["worker"].futures[0].set_result(result(reply, 0.25))
    return lp, parts


def said(voice):
    return [text for text, _ in voice.rendered]


def test_she_starts_once_two_sentences_are_ready_before_the_third_is_prepared():
    lp, parts = answering(SentenceVoice())
    lp.poll()
    assert said(parts["voice"]) == ["The sea was calm."] and parts["playback"].played == []
    lp.poll()
    assert said(parts["voice"]) == ["The sea was calm.", "It rained at noon."]
    assert len(parts["playback"].played) == 2                      # both, in order, at once
    lp.poll()
    assert len(parts["playback"].played) == 3
    assert {dominance for _, dominance in parts["voice"].rendered} == {0.25}      # one pitch throughout


def test_a_reply_of_one_sentence_does_not_wait_for_a_second():
    lp, parts = answering(SentenceVoice(), "The sea was calm.")
    lp.poll()
    assert len(parts["playback"].played) == 1


def test_finished_means_every_sentence_was_played_not_an_empty_queue():
    lp, parts = answering(SentenceVoice())
    lp.poll()
    lp.poll()
    parts["playback"].busy = False                   # a gap: two sentences are over, the third is not ready
    lp.poll()
    assert parts["worker"].finished == []            # nothing stored yet; the third is queued now
    lp.poll()
    assert parts["worker"].finished == []            # still sounding
    parts["playback"].busy = False
    lp.poll()
    assert parts["worker"].finished == [REPLY]       # the whole reply, word for word, once


def test_she_counts_as_speaking_during_a_gap_between_sentences():
    lp, parts = answering(SentenceVoice())
    lp.poll()
    lp.poll()
    parts["playback"].busy = False
    assert lp.she_is_speaking()
    lp._barge_in()                                   # he speaks in the gap
    lp.poll()
    assert parts["worker"].aborts == 1 and lp.interrupted == 1
    assert parts["worker"].finished == ["The sea was calm. It rained at noon."]
    assert len(parts["voice"].rendered) == 2         # nothing more is prepared


def test_he_cuts_in_after_one_sentence_is_ready_but_before_she_starts():
    lp, parts = answering(SentenceVoice())
    lp.poll()
    assert lp.she_is_speaking()                      # her answer is under way
    lp._barge_in()
    lp.poll()
    assert parts["playback"].played == [] and parts["worker"].finished == [""]    # she had said nothing


def test_a_sentence_ready_after_he_cut_in_is_discarded():
    voice = SentenceVoice()
    lp, parts = answering(voice)
    voice.during = {"slept": lambda: lp._barge_in()}               # he cuts in while it is prepared
    for _ in range(3):
        lp.poll()
    assert len(parts["playback"].played) == 2                      # never queued
    lp.poll()
    assert parts["worker"].finished == ["The sea was calm. It rained at noon."]


def test_he_cuts_in_while_the_very_first_sentence_is_prepared():
    voice = SentenceVoice()
    lp, parts = answering(voice)
    voice.during = {"sea": lambda: lp._barge_in()}
    lp.poll()
    assert parts["playback"].played == [] and parts["worker"].finished == [""]


def test_cut_off_inside_a_later_sentence_the_words_up_to_there_are_stored():
    lp, parts = answering(SentenceVoice())
    lp.poll()
    lp.poll()                                                      # 4 words + 4 words at 0.1 s each
    parts["playback"].remaining = 0.15                             # 0.65 s of 0.8 s was played
    lp._barge_in()
    lp.poll()
    assert parts["worker"].finished == ["The sea was calm. It rained"]


def test_if_the_second_sentence_fails_the_first_is_still_said_and_stored():
    lp, parts = answering(SentenceVoice(fail_on="rained"))
    lp.poll()
    lp.poll()                                                      # sentence 2 fails: 1 is played
    assert len(parts["playback"].played) == 1 and len(lp.failures) == 1 and parts["worker"].finished == []      # sentence 1 still sounding
    assert lp.she_is_speaking()
    parts["playback"].busy = False
    lp.poll()
    assert parts["worker"].finished == ["The sea was calm."]
    assert said(parts["voice"]) == ["The sea was calm."]           # nothing after a missing sentence


def test_if_a_later_sentence_fails_what_she_already_said_is_stored():
    lp, parts = answering(SentenceVoice(fail_on="slept"))
    for _ in range(3):
        lp.poll()
    parts["playback"].busy = False
    lp.poll()
    assert parts["worker"].finished == ["The sea was calm. It rained at noon."] and len(lp.failures) == 1


def test_if_the_device_refuses_everything_she_said_nothing():
    class Refusing(FakePlayback):
        def play(self, samples, rate):
            raise ValueError("refused at the device")

    lp, parts = loop(voice=SentenceVoice(), playback=Refusing())
    feed(lp, "..sss" + "." * 6)
    parts["worker"].futures[0].set_result(result(REPLY, 0.1))
    lp.poll()
    lp.poll()
    assert parts["worker"].finished == [""] and len(lp.failures) == 1


def test_if_the_device_refuses_a_later_sentence_what_she_already_said_is_stored():
    class Refusing(FakePlayback):
        def play(self, samples, rate):
            if self.played:
                raise ValueError("refused at the device")
            return super().play(samples, rate)

    lp, parts = loop(voice=SentenceVoice(), playback=Refusing())
    feed(lp, "..sss" + "." * 6)
    parts["worker"].futures[0].set_result(result(REPLY, 0.1))
    lp.poll()
    lp.poll()
    parts["playback"].busy = False
    lp.poll()
    assert parts["worker"].finished == ["The sea was calm."] and len(lp.failures) == 1


def test_if_the_first_sentence_fails_she_said_nothing():
    lp, parts = answering(SentenceVoice(fail_on="sea"))
    lp.poll()
    assert parts["worker"].finished == [""] and parts["playback"].played == []


def test_cut_off_after_a_failure_the_same_rule_holds():
    lp, parts = answering(SentenceVoice(fail_on="rained"))
    lp.poll()
    lp.poll()
    parts["playback"].remaining = 0.25                             # 0.15 s of sentence 1 was played
    lp._barge_in()
    lp.poll()
    assert parts["worker"].finished == ["The"]


def test_emphasis_marks_stay_in_what_is_stored():
    reply = "**The sea** was calm. It *really* rained. Then"
    lp, parts = answering(SentenceVoice(), reply)
    lp.poll()
    lp.poll()
    parts["playback"].remaining = 0.05
    lp._barge_in()
    lp.poll()
    stored = parts["worker"].finished[0]
    assert stored == "**The sea** was calm. It *really*"
    assert reply.startswith(stored)


def test_his_new_words_wait_until_her_cut_reply_is_stored():
    lp, parts = answering(SentenceVoice())
    lp.poll()
    lp.poll()
    feed(lp, "sss" + "." * 6)
    for _ in range(3):
        lp.poll()
    assert parts["worker"].finished and REPLY.startswith(parts["worker"].finished[0]) and len(parts["worker"].turns) == 2


def test_the_real_voice_says_exactly_what_it_said_before_only_earlier():
    pytest.importorskip("misaki")
    import torch

    from nyrel.voice.kokoro import KokoroVoice

    class Keeping(FakePlayback):
        def __init__(self):
            super().__init__()
            self.audio = []

        def play(self, samples, rate):
            self.audio.append(samples)
            return super().play(samples, rate)

    reply = "**The sea** was calm. It rained at *noon*! Then Naveen slept. \U0001f60a"
    voice, playback = KokoroVoice(spelled_log=None), Keeping()
    torch.manual_seed(7)
    whole, marks = voice.render_marked(reply, dominance=0.25)
    lp, parts = loop(voice=voice, playback=playback)
    feed(lp, "..sss" + "." * 6)
    parts["worker"].futures[0].set_result(result(reply, 0.25))
    torch.manual_seed(7)
    for _ in range(4):
        lp.poll()
    assert len(playback.audio) == 3 and np.array_equal(np.concatenate(playback.audio), whole)
    turn = lp._turn
    assert [c for _, c in turn.marks] == [c for _, c in marks]
    assert np.allclose([s for s, _ in turn.marks], [s for s, _ in marks], atol=1e-4)
