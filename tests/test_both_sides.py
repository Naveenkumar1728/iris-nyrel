"""Memory holds both sides of a conversation, each with its source (R3, R4; step 1 of 2026-09-30).

The question these answer: after a conversational turn, is her own reply written to memory with
its source, so that immediate memory can put it back in her own turn and anything that needs to
know whose words an item holds (the comparator, R11) can read it off the item? It is — written at
`Orchestrator.take_turn`, read back by `Orchestrator._conversation`. What her reply does NOT
carry is a loudness: its output level is not measured, so it stores none (R8).

No model anywhere: the stub reasoner, and a backend double that records the role turns.
"""

import numpy as np

from nyrel.emotion.pad import PADCoordinate
from nyrel.llm.turns import TurnReasoner
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import Reasoned, StubReasoner, Turn
from nyrel.substrate.items import Origin


def instance(reasoner=None, seed=5):
    return Orchestrator(reasoner=reasoner or StubReasoner(settling=0.6),
                        rng=np.random.default_rng(seed))


def test_her_reply_is_written_to_memory_with_its_source():
    orchestrator = instance()
    result = orchestrator.take_turn("the bridge was closed this morning", 0.37)

    lead, hers = orchestrator.substrate.items[-2:]
    assert lead.origin is Origin.LEAD and not lead.origin.hers
    assert lead.content == "the bridge was closed this morning"      # as heard, unedited (R4)
    assert lead.amplitude == 0.37                                     # heard, so it has a loudness

    assert hers.origin is Origin.EAL_CONVERSATIONAL and hers.origin.hers
    assert hers.content == result.response                            # her words, exactly
    assert hers.amplitude is None                                     # absent, not zero (R8)
    assert hers.sequence == lead.sequence + 1


class Remembering(StubReasoner):
    """Keeps the conversation `reply` was handed, turn by turn."""

    def __init__(self):
        super().__init__(settling=0.6)
        self.conversations: list[list[Turn]] = []

    def reply(self, conversation, coordinate):
        self.conversations.append(list(conversation))
        return super().reply(conversation, coordinate)


def test_her_stored_reply_comes_back_in_her_own_turn():
    reasoner = Remembering()
    orchestrator = instance(reasoner)
    first = orchestrator.take_turn("the bridge was closed this morning", 0.37)
    orchestrator.take_turn("so i walked the long way round", 0.41)

    assert reasoner.conversations[0] == [Turn("the bridge was closed this morning", hers=False)]
    assert reasoner.conversations[1] == [
        Turn("the bridge was closed this morning", hers=False),
        Turn(first.response, hers=True),                              # read back from memory
        Turn("so i walked the long way round", hers=False),
    ]


def test_her_thoughts_are_not_part_of_the_conversation():
    """R9: what she thinks in a silence stays in her own world; only spoken words are turns."""
    reasoner = Remembering()
    orchestrator = instance(reasoner)
    first = orchestrator.take_turn("the bridge was closed this morning", 0.37)
    orchestrator.escalate_silence()                                   # one thought, stored
    assert orchestrator.substrate.items[-1].origin is Origin.EAL_MONOLOGUE
    orchestrator.take_turn("so i walked the long way round", 0.41)

    assert reasoner.conversations[1] == [
        Turn("the bridge was closed this morning", hers=False),
        Turn(first.response, hers=True),
        Turn("so i walked the long way round", hers=False),
    ]


class Roles:
    """A steering backend double that records the role turns it is given."""

    steers = True

    def __init__(self):
        self.turns = []

    def generate_turns(self, turns, temperature, coordinate=None):
        self.turns.append(list(turns))
        return f"reply number {len(self.turns)}"


def test_the_model_receives_her_earlier_reply_in_the_assistant_role_and_nothing_else():
    backend = Roles()
    orchestrator = instance(TurnReasoner(backend))
    orchestrator.take_turn("the bridge was closed this morning", 0.37)
    orchestrator.take_turn("so i walked the long way round", 0.41)

    assert backend.turns[0] == [("user", "the bridge was closed this morning")]
    assert backend.turns[1] == [
        ("user", "the bridge was closed this morning"),
        ("assistant", "reply number 1"),
        ("user", "so i walked the long way round"),
    ]


def test_a_reply_and_a_thought_are_text_only():
    # R7: nothing but words comes back, so nothing but words can be stored as hers.
    reasoned = StubReasoner().reply([Turn("hello", hers=False)], PADCoordinate(0.1, 0.2, 0.3))
    assert isinstance(reasoned, Reasoned) and not hasattr(reasoned, "pad")
