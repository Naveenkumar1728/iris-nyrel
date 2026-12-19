"""The state machine (§5).

Deliberately dumb. It knows which states exist and which transitions are legal,
and nothing else — no policy, no thresholds, no reasoning. Whether genesis has
converged is measured by the QC layer; whether the user has gone quiet is
observed by the caller; this only records where the instance is and refuses
transitions the design does not have.

`GENESIS` exists once and is never re-entered, even if it was interrupted before
converging. That is enforced here rather than left to convention, because it is
the one irreversible fact about an instance's life.
"""

from __future__ import annotations

from enum import Enum


class State(Enum):
    GENESIS = "genesis"
    ACTIVE = "active"
    SILENCE_WAITING = "silence_waiting"
    IDLE = "idle"


class Event(Enum):
    GENESIS_CONVERGED = "genesis_converged"
    USER_INPUT = "user_input"
    SILENCE_DETECTED = "silence_detected"
    ESCALATION_CONVERGED = "escalation_converged"


_TRANSITIONS: dict[tuple[State, Event], State] = {
    (State.GENESIS, Event.GENESIS_CONVERGED): State.IDLE,
    (State.GENESIS, Event.USER_INPUT): State.ACTIVE,
    (State.IDLE, Event.USER_INPUT): State.ACTIVE,
    (State.ACTIVE, Event.SILENCE_DETECTED): State.SILENCE_WAITING,
    (State.SILENCE_WAITING, Event.USER_INPUT): State.ACTIVE,
    (State.SILENCE_WAITING, Event.ESCALATION_CONVERGED): State.IDLE,
}


class StateMachine:
    def __init__(self, state: State = State.GENESIS) -> None:
        self._state = state
        self._genesis_left = state is not State.GENESIS

    @property
    def state(self) -> State:
        return self._state

    @property
    def genesis_is_over(self) -> bool:
        """True once the instance has left GENESIS. Never becomes False again.

        A reported diagnostic, not the enforcement. What actually makes GENESIS
        unreachable is the transition table having no edge into it; this flag
        exists so a caller can ask whether an instance is past its first phase
        without inspecting the current state, which would conflate "not in
        genesis now" with "has been through genesis". Nothing in `nyrel/` reads
        it yet — see §5.
        """
        return self._genesis_left

    def can(self, event: Event) -> bool:
        return (self._state, event) in _TRANSITIONS

    def fire(self, event: Event) -> State:
        try:
            destination = _TRANSITIONS[(self._state, event)]
        except KeyError:
            raise ValueError(
                f"no transition from {self._state.value} on {event.value}"
            ) from None
        if destination is State.GENESIS:  # pragma: no cover - none exists
            raise ValueError("GENESIS is never re-entered")
        if self._state is State.GENESIS:
            self._genesis_left = True
        self._state = destination
        return self._state
