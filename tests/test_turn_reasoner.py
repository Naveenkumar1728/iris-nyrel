"""Her reasoner: role turns in, words out, nothing else (R1, R2, R3, R7; D2). No model.

The backend here is a double that records exactly what it is handed. What these pin:

* the ONLY text that reaches the model is the turns themselves, each in its role by known source;
* a reply with no words, or carrying think markup, is refused and counted by cause — never
  stored or spoken;
* when a conversation outgrows the context window the OLDEST turns leave (D2), counted;
* a backend that cannot steer is refused at construction (R7).
"""

import pytest

from nyrel import config
from nyrel.emotion.pad import PADCoordinate
from nyrel.llm.emission import EmissionError
from nyrel.llm.turns import ROLE, TurnReasoner
from nyrel.runtime.reasoner import Turn

COORDINATE = PADCoordinate(0.31, -0.22, 0.13)


class Recording:
    steers = True

    def __init__(self, replies=("Something said.",), fits=None, stream_fits=None):
        self.calls = []
        self.streams = []
        self._replies = list(replies)
        self._fits = fits
        self._stream_fits = stream_fits

    def generate_turns(self, turns, temperature, coordinate=None):
        self.calls.append((list(turns), temperature, coordinate))
        return self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]

    def generate_stream(self, lines, temperature, coordinate=None):
        self.streams.append((list(lines), temperature, coordinate))
        return self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]

    def stream_fits(self, lines):
        return True if self._stream_fits is None else self._stream_fits(lines)

    def prompt_fits(self, turns):
        return True if self._fits is None else self._fits(turns)


CONVERSATION = [
    Turn("the bridge was closed this morning", hers=False),
    Turn("Which bridge?", hers=True),
    Turn("the one by the mill", hers=False),
]


def test_only_the_turns_reach_the_model_each_in_its_role():
    backend = Recording()
    TurnReasoner(backend).reply(CONVERSATION, COORDINATE)

    turns, temperature, coordinate = backend.calls[0]
    assert turns == [
        ("user", "the bridge was closed this morning"),
        ("assistant", "Which bridge?"),
        ("user", "the one by the mill"),
    ]
    assert coordinate == COORDINATE                       # emotion travels as a vector (R7)
    assert temperature == config.LLM_TEMPERATURE_CONVERSATION
    # No third thing: no system turn, no frame, no label, no number, no thinking suffix.
    assert {role for role, _ in turns} <= set(ROLE.values())
    assert all(text in {turn.text for turn in CONVERSATION} for _, text in turns)
    assert not any("/no_think" in text for _, text in turns)


def test_thinking_from_nothing_sends_nothing():
    """Genesis's first pass: an empty memory is an empty stream, not an authored stand-in.
    (Until 2026-10-13 it was an empty turn list; a thought is no longer given turns.)"""
    backend = Recording()
    TurnReasoner(backend).think([], COORDINATE)
    assert backend.streams[0][0] == [] and backend.calls == []


def test_a_thought_is_given_her_own_lines_as_one_stream_and_no_turns():
    """B1, ruled for production 2026-10-13. Was `test_reply_and_think_are_the_same_operation_
    on_different_turns`, which pinned her lines into `assistant` turns."""
    backend = Recording()
    reasoner = TurnReasoner(backend)
    memory = [Turn("a thought she had", hers=True), Turn("another", hers=True)]
    assert reasoner.think(memory, COORDINATE).text == "Something said."
    lines, temperature, coordinate = backend.streams[0]
    assert lines == ["a thought she had", "another"]          # her words, in order, and nothing else
    assert coordinate == COORDINATE and temperature == config.LLM_TEMPERATURE_CONVERSATION
    assert backend.calls == []                                # no role turn was rendered for a thought


def test_the_leads_words_are_refused_from_her_stream_not_passed_in_unmarked():
    backend = Recording()
    with pytest.raises(ValueError, match="her own text"):
        TurnReasoner(backend).think(CONVERSATION, COORDINATE)
    assert backend.streams == [] and backend.calls == []


def test_a_reply_is_still_given_role_turns():
    """Conversation as a stream was dropped (2026-10-13): a reply never uses the stream path."""
    backend = Recording()
    TurnReasoner(backend).reply(CONVERSATION, COORDINATE)
    assert backend.streams == [] and len(backend.calls) == 1


@pytest.mark.parametrize("thought, kind", [
    ("", "empty_text"),
    ("  \t ", "empty_text"),
    ("<think>hm</think> a line", "thinking_leaked"),
    ("one line\nand a second", "more_than_one_line"),
])
def test_an_unusable_thought_is_refused_and_counted_by_cause(thought, kind):
    reasoner = TurnReasoner(Recording(replies=(thought,)))
    with pytest.raises(EmissionError):
        reasoner.think([Turn("a thought she had", hers=True)], COORDINATE)
    assert reasoner.refusals_by_kind == {kind: 1}


def test_the_oldest_lines_leave_her_stream_when_the_context_is_full():
    """D2 for a stream: oldest first, counted — and unlike a conversation it may empty
    entirely, because nothing in it is "the turn being answered"."""
    backend = Recording(stream_fits=lambda lines: len(lines) <= 1)
    reasoner = TurnReasoner(backend)
    reasoner.think([Turn("first", hers=True), Turn("second", hers=True), Turn("third", hers=True)],
                   COORDINATE)
    assert backend.streams[0][0] == ["third"] and reasoner.left_out == 2


def test_a_backend_that_cannot_continue_a_stream_is_refused_for_thinking():
    class TurnsOnly:
        steers = True

        def generate_turns(self, turns, temperature, coordinate=None):
            return "Fine."

    with pytest.raises(ValueError, match="stream"):
        TurnReasoner(TurnsOnly()).think([], COORDINATE)


@pytest.mark.parametrize("reply, kind", [
    ("", "empty_text"),
    ("   \n\t ", "empty_text"),
    ("<think>hm</think> Fine.", "thinking_leaked"),
    ("Fine. </think>", "thinking_leaked"),
])
def test_an_unusable_reply_is_refused_and_counted_by_cause(reply, kind):
    reasoner = TurnReasoner(Recording(replies=(reply,)))
    assert reasoner.refusals_by_kind == {}
    with pytest.raises(EmissionError):
        reasoner.reply(CONVERSATION, COORDINATE)
    assert reasoner.refusals_by_kind == {kind: 1}


def test_a_usable_reply_counts_no_refusal():
    reasoner = TurnReasoner(Recording())
    assert reasoner.reply(CONVERSATION, COORDINATE).text == "Something said."
    assert reasoner.refusals_by_kind == {}


def test_the_oldest_turns_leave_when_the_context_is_full():
    """D2: the context window is immediate memory's only limit. Oldest first, and counted."""
    backend = Recording(fits=lambda turns: len(turns) <= 2)
    reasoner = TurnReasoner(backend)
    reasoner.reply(CONVERSATION, COORDINATE)

    assert backend.calls[0][0] == [("assistant", "Which bridge?"), ("user", "the one by the mill")]
    assert reasoner.left_out == 1


def test_nothing_leaves_while_the_conversation_fits():
    backend = Recording(fits=lambda turns: True)
    reasoner = TurnReasoner(backend)
    reasoner.reply(CONVERSATION, COORDINATE)
    assert len(backend.calls[0][0]) == len(CONVERSATION) and reasoner.left_out == 0


def test_the_newest_turn_is_never_dropped_to_make_room():
    # What the lead just said is the turn being answered; the loop stops at one turn.
    backend = Recording(fits=lambda turns: False)
    reasoner = TurnReasoner(backend)
    reasoner.reply(CONVERSATION, COORDINATE)
    assert backend.calls[0][0] == [("user", "the one by the mill")]
    assert reasoner.left_out == 2


def test_a_backend_that_cannot_steer_is_refused():
    class Unsteered:
        steers = False

    with pytest.raises(ValueError, match="cannot steer"):
        TurnReasoner(Unsteered())
