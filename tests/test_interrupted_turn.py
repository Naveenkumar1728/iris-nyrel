"""An interrupted turn stores his words as heard and her reply up to where she was actually cut off
(the lead's decision, 2026-10-22; LISTEN-C storage).

* A turn whose reply is voiced is TWO-PHASE in the listening loop: `take_turn(..., defer_reply=
  True)` writes his words once her reply exists; `finish_turn(spoken)` writes her reply as far as
  it was actually spoken — all of it, part of it, or none.
* A turn interrupted while her reply is still being generated stores his words and nothing of
  hers (she had said nothing), and still raises `GenerationAborted` so the caller knows.
* Every other caller is unchanged: a plain `take_turn` writes both at once, as before.
"""

import numpy as np
import pytest

from nyrel.llm.backend import GenerationAborted
from nyrel.qc.log import StateTag
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import StubReasoner
from nyrel.substrate.items import Origin
from nyrel.voice import timing


def her(**kw):
    return Orchestrator(reasoner=kw.pop("reasoner", StubReasoner(settling=0.6)), rng=np.random.default_rng(3))


def origins(o):
    return [i.origin for i in o.substrate.items]


def test_a_plain_turn_is_unchanged_his_words_and_her_whole_reply_at_once():
    o = her()
    result = o.take_turn("the rain stopped at noon", 0.1)
    assert origins(o)[-2:] == [Origin.LEAD, Origin.EAL_CONVERSATIONAL]
    assert o.substrate.items[-1].content == result.response
    assert result.magnitude is not None


def test_a_deferred_turn_writes_his_words_first_and_her_reply_only_when_finished():
    o = her()
    before = len(o.substrate)
    result = o.take_turn("the rain stopped at noon", 0.1, defer_reply=True)
    assert len(o.substrate) == before + 1 and origins(o)[-1] is Origin.LEAD
    assert o.substrate.items[-1].content == "the rain stopped at noon"
    log_before = len(o.log)
    done = o.finish_turn(result.response)
    assert origins(o)[-1] is Origin.EAL_CONVERSATIONAL and o.substrate.items[-1].content == result.response
    assert len(o.log) == log_before + 1 and o.log.entries[-1].tag is StateTag.NORMAL_TURN
    assert done.magnitude is not None


def test_her_reply_is_stored_only_as_far_as_she_actually_spoke():
    o = her()
    result = o.take_turn("tell me about the sea", 0.1, defer_reply=True)
    spoken = result.response.split()[0]
    o.finish_turn(spoken)
    assert o.substrate.items[-1].origin is Origin.EAL_CONVERSATIONAL
    assert o.substrate.items[-1].content == spoken


def test_if_she_said_nothing_only_his_words_are_stored():
    o = her()
    before = len(o.substrate)
    result = o.take_turn("tell me about the sea", 0.1, defer_reply=True)
    o.finish_turn("")
    assert len(o.substrate) == before + 1 and origins(o)[-1] is Origin.LEAD
    assert o.log.entries[-1].tag is StateTag.NORMAL_TURN


def test_only_a_prefix_of_her_own_reply_can_be_stored():
    o = her()
    o.take_turn("tell me about the sea", 0.1, defer_reply=True)
    with pytest.raises(ValueError, match="not what she began to say"):
        o.finish_turn("words she never generated")


def test_nothing_else_runs_while_her_reply_is_still_being_voiced():
    o = her()
    o.take_turn("tell me about the sea", 0.1, defer_reply=True)
    with pytest.raises(RuntimeError, match="being voiced"):
        o.take_turn("another sentence", 0.1)
    with pytest.raises(RuntimeError, match="no reply"):
        her().finish_turn("anything")


class AbortingReasoner(StubReasoner):
    def reply(self, conversation, coordinate):
        raise GenerationAborted("he spoke while she was still generating")


def test_interrupted_while_generating_his_words_are_stored_and_the_abort_still_reaches_the_caller():
    o = her(reasoner=AbortingReasoner(settling=0.6))
    before, log_before = len(o.substrate), len(o.log)
    with pytest.raises(GenerationAborted):
        o.take_turn("wait, listen to this", 0.1)
    assert len(o.substrate) == before + 1 and origins(o)[-1] is Origin.LEAD
    assert o.substrate.items[-1].content == "wait, listen to this"
    assert len(o.log) == log_before + 1                      # the turn is a step: measured and logged


class FailingReasoner(StubReasoner):
    def reply(self, conversation, coordinate):
        raise RuntimeError("the model failed")


def test_a_turn_that_failed_for_any_other_reason_still_writes_nothing():
    o = her(reasoner=FailingReasoner(settling=0.6))
    before = len(o.substrate)
    with pytest.raises(RuntimeError):
        o.take_turn("wait, listen to this", 0.1)
    assert len(o.substrate) == before


# ── where she was cut off: played seconds -> the words she actually said ─────

def test_the_spoken_prefix_is_every_word_whose_sound_was_fully_played():
    text = "Oh hello there, my friend."
    # (sound of the token ends at s, the token ends at char); the full stop is a token with sound
    marks = [(0.30, 2), (0.70, 8), (1.10, 14), (1.40, 18), (2.00, 25), (2.10, 26)]
    assert timing.spoken_prefix(text, marks, 0.0) == ""
    assert timing.spoken_prefix(text, marks, 0.29) == ""
    assert timing.spoken_prefix(text, marks, 0.70) == "Oh hello"
    assert timing.spoken_prefix(text, marks, 1.20) == "Oh hello there"
    assert timing.spoken_prefix(text, marks, 99.0) == text


def test_word_ends_account_for_the_silences_inserted_after_decoding():
    # Two tokens, each two ids; frames of 100 samples. Token 0 ends at frame 3 (sample 300), token
    # 1 at frame 5 (sample 500); a 50-sample silence was inserted at sample 400, between them.
    bounds = [0, 1, 2, 3, 4, 5, 6]                           # pad, id0, id1, id2, id3, pad
    marks = timing.token_marks(bounds, samples_per_frame=100.0,
                               placements=[{"at_output_sample": 400, "samples": 50}],
                               id_token=[0, 0, 1, 1], token_end=[5, 11], rate=100)
    assert marks == [(3.0, 5), (5.5, 11)]                    # only the later token moves
