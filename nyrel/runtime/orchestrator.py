"""Turn sequencing (§5, §6).

**This layer sequences and owns nothing else.** It holds the state machine,
orders the steps of a turn, runs the genesis loop and silence escalation, and
routes values between components. Every decision belongs to a component it
calls: EAL decides the emotion, the QC layer measures convergence, the reward
layer scores and consolidates, 7DS measures drift and biases retrieval, the
reasoner produces text. If a policy question ever appears in this file, it is in
the wrong file — the model-free layers would have stopped being the system and
become helpers to it.

**Turn order, and why it is this order** (§6 Phase 1, §7, §11; revised by R1-R9):

1. Snapshot the substrate — this is the turn's opening state, and §7's write
   ordering measures each write's weight against the delta accumulated from here.
2. Self-reference is MEASURED from the lead's sentence against her memory (R6);
   with no memory it is absent, not zero. (R1 removed the summariser that used to
   grade it.)
3. Her reaction to the sentence is READ from her own activations, no vector applied
   (Q1). EAL then decides the applied emotion from the sentence as heard (R5): her
   memory's emotion by match strength, the read reaction by novelty, the reflexes,
   and temperament and moment variation when a magnitude is set — matched by meaning
   and feeling (D1), reading standing from the reward ledger.
4. She replies, given the recent conversation in its roles (R3) and steered by the
   applied emotion as a control vector only (R7). No frame text (R2).
5. Both sides are written — the lead's words as heard (R4), her reply — each
   weighted by how much the turn changed her (R8), each carrying its measured
   self-reference separately (D3), the lead's words carrying her read reaction.
6. The *previous* turn's prediction settles against this turn's coordinate —
   one turn late, which is what makes the reward carry new information.
7. Credited experience consolidates into the emotional pattern.
8. The full-turn delta is measured and logged with its tag and both coordinates.
9. This turn's decision is recorded, predicting the next.

Settling before consolidating matters: the prediction was made about where this
turn would land, so it must be scored against that before consolidation moves
the coordinate again.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import numpy as np

from nyrel import config
from nyrel.eal.encoding import ESVCEncoder, make_content_encoder
from nyrel.eal.instance import AppliedEmotion, EALInstance
from nyrel.emotion.pad import PADCoordinate

# The reasoner seam's refusal type, not a transport's. `nyrel.llm.emission`
# imports no client library and no `config`; it is the backend-neutral half of
# the seam whose protocol lives in `nyrel.runtime.reasoner`, so this couples the
# orchestrator to the seam's contract rather than to a model or a transport. A
# `Reasoner` may refuse, and a caller that loops over one has to say what a
# refusal means for the loop.
from nyrel.llm.backend import GenerationAborted
from nyrel.llm.emission import EmissionError
from nyrel.qc.convergence import resting_baseline, settled
from nyrel.qc.delta import DeltaMeter
from nyrel.qc.log import DeltaLog, StateTag
from nyrel.reward.cycle import SelfRewardCycle, TurnReward
from nyrel.reward.plasticity import EmotionalConsolidation
from nyrel.runtime import carry as carry_rule
from nyrel.runtime.durable import dumps_finite, read_save, report, write_durably
from nyrel.runtime.machine import Event, State, StateMachine
from nyrel.runtime.reasoner import Reasoned, Reasoner, StubReasoner, Turn
from nyrel.runtime.seed import AmplitudeReflex, jittered_start
from nyrel.safety.sevendes import MODES as SEVENDS_MODES, SevenDS, describe
from nyrel.substrate.items import MemoryItem, Origin
from nyrel.substrate.relevance import above_floor, held, relevance_to_newest
from nyrel.substrate.store import Substrate
from nyrel.substrate.weighting import measured_self_reference, self_referentiality_weight

SEVENDS_LOG = logging.getLogger("nyrel.sevends")
"""7DS's monitoring record: one line per reading, after every step (ruling S5)."""


@dataclass(frozen=True, slots=True)
class TurnResult:
    state: State
    applied: AppliedEmotion
    response: str
    reward: TurnReward | None
    magnitude: float | None
    """The turn's QC delta; None from a deferred `take_turn`, whose turn ends at `finish_turn`."""


@dataclass(frozen=True, slots=True)
class GenesisOutcome:
    """How genesis ended: the count, and whether it actually converged.

    Two facts rather than one, because they coincide at the boundary and a
    single integer collapses them. `run_genesis` returned `max_iterations` both
    when the cap was reached without converging and when the last permitted
    iteration happened to converge, so three rows of §18.27's scale table could
    not be read after the fact.
    """

    iterations: int
    """Passes that actually happened — that produced a write and a delta.

    Not the number of times round the loop: a refused pass produced nothing, so
    counting it here would report work that was never done.
    """

    converged: bool

    refusals: int
    """Passes the seam refused, which therefore did not happen.

    A third fact, for the same reason there are two: `converged=False` with the
    budget consumed says nothing on its own about *why*. A run that refused
    every pass reports `iterations=0, refusals=max_iterations`; one that ran
    every pass and never settled reports `iterations=max_iterations,
    refusals=0`. Without this the two are the same outcome object.

    Deliberately not defaulted. Both construction sites set it, and a default
    would make it the one field a future caller could leave unstated — which is
    exactly how a count of a thing that should be rare becomes a count of
    nothing. Distinct from `Reasoner.refusals_by_kind`, which is a lifetime
    total by cause on the reasoner; this is refusals during this run, and the
    two answer different questions.
    """


class Orchestrator:
    """One instance's running loop."""

    def __init__(
        self,
        reasoner: Reasoner | None = None,
        substrate: Substrate | None = None,
        rng: np.random.Generator | None = None,
        monitor=None,
        temperament_scale: float | None = None,
        moment_scale: float | None = None,
        content_encoder=None,
    ) -> None:
        """`monitor`, optional, is called as `monitor(kind, text)` with every thought she
        has (genesis, silence, idle) — R9's monitoring log for the lead to read. Her thoughts
        reach nothing else outside her: never the voice.

        `temperament_scale` and `moment_scale` are the two randomness magnitudes of Q1, per
        axis, in PAD units: the spread her temperament is drawn from once, here, at birth, and
        the spread of the variation drawn afresh at every decision. **Both default to None,
        which means ABSENT, and the production entry point passes neither**: the lead has not
        set a magnitude, and an unset magnitude must not be a number someone picked. With
        None there is no draw and no term. Tests pass provisional values explicitly.

        `content_encoder` is the content half of the match signature, handed in through the
        seam (Q4): the production entry point passes the meaning encoder the backend holds
        (D1); with none, the model-free default (`config.CONTENT_ENCODER`) is used, which is
        what keeps the whole machine testable with no model. One encoder object serves
        storage and both EAL instances, so there is one content space. Its measured noise
        floor is looked up by its identity and an encoder without one is refused."""
        generator = rng or np.random.default_rng()
        self._rng = generator
        self._reasoner = reasoner or StubReasoner()
        self._substrate = substrate or Substrate()
        self._monitor = monitor
        self._conversation_start = len(self._substrate)
        """Index of the first item of the current conversation (R3's immediate memory).
        Set when she enters ACTIVE from anywhere but a silence within the same conversation."""
        # The carry (L1; ruled for production 2026-12-19): chosen at a conversation's first
        # reply and again whenever it plus the conversation no longer fits (LL.3). Derived from
        # memory item sequences, never saved: a restart chooses it again from the same items.
        self._carried: list[Turn] = []
        self._carried_for: int | None = None
        self.last_carry: dict | None = None
        """DIAGNOSTIC: the latest choice's record (`carry.select`), for logs and harnesses. Read
        by nothing that decides anything."""
        self._carry_prediction_due = False
        """Set at the D2 exit (and on restore, which ends any conversation): the next carry can
        be predicted and pre-computed (LL.6). Taken by `take_carry_prediction`."""
        self._machine = StateMachine()
        self._log = DeltaLog()
        self._meter = DeltaMeter()
        self._reflex = AmplitudeReflex()

        start = jittered_start(generator)
        self._substrate.main_emotion = start
        self._substrate.self_referential_emotion = start

        # Q1 temperament: drawn once, after the starting coordinate so that adding it moved
        # no existing start, and never drawn again. None when no magnitude is set. Persisted
        # with her since L5 (`save` / `restore` restore it, never draw it again): fixed for life.
        for name, scale in (("temperament_scale", temperament_scale), ("moment_scale", moment_scale)):
            if scale is not None and not (np.isfinite(scale) and scale >= 0.0):
                raise ValueError(f"{name} must be a finite non-negative spread or None, got {scale}")
        self._moment_scale = moment_scale
        self._temperament = (
            None if temperament_scale is None
            else PADCoordinate(*generator.normal(0.0, temperament_scale, 3))
        )
        self._unread = 0
        self.restored_from_backup: str | None = None
        """Why her state came from the backup rather than the main save (E1), or None. Reported
        loudly when it happens; kept here so a caller can show it too."""

        # Micro-AI #2 on the general side, #3 on the self-referential side —
        # separate instances over one store (§8).
        shared = content_encoder if content_encoder is not None else make_content_encoder()
        if shared.identity not in config.RELEVANCE_NOISE_FLOORS:
            raise ValueError(
                f"no relevance noise floor has been measured for the content encoder "
                f"{shared.identity!r}; D6's floor belongs to the encoder it was measured in, "
                f"so this is refused rather than given another encoder's number")
        self._relevance_floor = config.RELEVANCE_NOISE_FLOORS[shared.identity]
        self._conversational = EALInstance(
            view_position=0.0,
            encoder=ESVCEncoder(shared),
            eps=config.EAL_DBSCAN_EPS_CONVERSATIONAL,
            min_samples=config.EAL_DBSCAN_MIN_SAMPLES_CONVERSATIONAL,
        )
        self._monologue = EALInstance(
            view_position=1.0,
            encoder=ESVCEncoder(shared),
            eps=config.EAL_DBSCAN_EPS_MONOLOGUE,
            min_samples=config.EAL_DBSCAN_MIN_SAMPLES_MONOLOGUE,
        )
        # One stateless content encoder for storage. Deliberately not either
        # EAL instance's: those carry per-instance situational scales, and the
        # stored block must be scale-free so it means one thing everywhere.
        self._content_encoder = ESVCEncoder(shared)
        self._cycle = SelfRewardCycle()
        self._consolidation = EmotionalConsolidation(start=start)
        # D-7DS (2026-10-19): 7DS watches the WHOLE substrate — every emotion channel — on its
        # live updates, after every step in every mode. Whether its reading pulls on a thought's
        # retrieval is `config.SEVENDS_PULL`: OFF by the lead's ruling S5 (2026-10-20), watch and
        # report only.
        self._guard = SevenDS()
        self.last_regulation = None
        """7DS's latest reading of her whole substrate, refreshed after every step (genesis pass,
        turn, silence attempt, idle thought) and logged to `nyrel.sevends`. DIAGNOSTIC while the
        pull is off (S5): read by the monitoring view and the log, by nothing that acts. With the
        pull on it sets the bias on the next thought's retrieval."""
        self._step_applied: PADCoordinate | None = None
        self._step_written: list[PADCoordinate] = []
        self._pending_reply = None
        """A deferred turn's reply, waiting for `finish_turn` (the listening loop)."""

    # ── Her state across a restart (L5, lead 2026-10-14) ────────────────────

    STATE_FORMAT_VERSION = 1
    _STATE_PARTS = ("substrate", "reward", "qc_log", "meter", "reflex", "temperament",
                    "unread", "state")

    def save(self, path) -> None:
        """Write everything she has earned to `path`, whole or not at all (L5).

        Earned, and so saved: her memory and both emotions (the substrate), the reward cycle
        and the consolidation ACCUMULATOR (not its readout, `reward.persistence`), the QC log
        and the scale deltas are measured against, the loudness scale, her temperament, the
        count of unread decisions, and the state she was in.

        Derived, and so NOT saved: clusters and the match encoders' situational scales. Both
        are rebuilt by re-ingesting her memory in the order it was written, which replays
        exactly what built them (`tests/test_restart.py` pins that the result is identical).
        Settings — the randomness magnitudes, the reasoner, the encoder — belong to whoever
        builds her and are handed to `restore`.

        Not saved: the random generator's position. A restart draws afresh, as a new moment.
        """
        from pathlib import Path

        from nyrel.reward import persistence as reward_persistence
        from nyrel.substrate import persistence as substrate_persistence

        payload = {
            "format_version": self.STATE_FORMAT_VERSION,
            "substrate": substrate_persistence.to_dict(
                self._substrate, self._content_encoder.content_identity),
            "reward": reward_persistence.to_dict(self._cycle, self._consolidation),
            "qc_log": self._log.to_records(),
            "meter": self._meter.state_dict(),
            "reflex": self._reflex.state_dict(),
            "temperament": (None if self._temperament is None
                            else [float(v) for v in self._temperament.to_array()]),
            "unread": self._unread,
            "state": self._machine.state.value,
        }
        # E1/E3 (2026-10-19): a non-finite value is refused, never written; the file is flushed
        # to disk before it replaces the old one, and the old one is kept as a backup.
        write_durably(Path(path), dumps_finite(payload))

    @classmethod
    def restore(
        cls,
        path,
        *,
        reasoner: Reasoner | None = None,
        rng: np.random.Generator | None = None,
        monitor=None,
        temperament_scale: float | None = None,
        moment_scale: float | None = None,
        content_encoder=None,
    ) -> "Orchestrator":
        """Her, as `save` left her (L5). Refuses anything that is not a whole save.

        **Never a silent fresh start.** A missing file raises `FileNotFoundError`; a file
        holding only her memories (`substrate.persistence.save`) is refused, because restoring
        it would give her memories back with a NEW emotion, an empty QC log and no reward
        history — exactly the reset L5 exists to prevent; an unknown format, a missing part, or
        memory written by another content encoder is refused with the reason. Whoever builds
        her decides what a missing file means (the entry point: a first life).

        **A restart ends any conversation.** She comes back in IDLE, or still in GENESIS if
        genesis had not converged, and an outstanding prediction is discarded — the same rule
        as a conversation ending in silence (`escalate_silence`): a prediction about a turn has
        no outcome once there is no conversation. (An interpretation of L5, approved by the lead on
        2026-10-15.)

        Her temperament is the one saved, never drawn again: it is fixed for life (Q1).
        `temperament_scale` is validated as at birth and otherwise unused here.
        """
        from pathlib import Path

        from nyrel.reward import persistence as reward_persistence
        from nyrel.substrate import persistence as substrate_persistence

        # E1 (2026-10-19): an unreadable or missing main save falls back to its backup, LOUDLY.
        payload, fell_back = read_save(Path(path))
        if fell_back is not None:
            report(f"her state was restored from its BACKUP: {fell_back}. Whatever she lived after "
                   f"that backup was written is not in it.")
        if "items" in payload and "substrate" not in payload:
            raise ValueError(
                "this is a memory-only save (substrate.persistence): it has her memories but "
                "not her emotion state, QC log and reward state (L5); refused rather than "
                "restoring her memories with a fresh emotion and an empty history")
        if payload.get("format_version") != cls.STATE_FORMAT_VERSION:
            raise ValueError(f"unsupported her-state format version "
                             f"{payload.get('format_version')!r}, expected "
                             f"{cls.STATE_FORMAT_VERSION}; refused")
        missing = [part for part in cls._STATE_PARTS if part not in payload]
        if missing:
            raise ValueError(f"her saved state is missing {', '.join(missing)}; refused rather "
                             f"than filling the gap with a fresh value")

        encoder = content_encoder if content_encoder is not None else make_content_encoder()
        substrate = substrate_persistence.from_dict(payload["substrate"], encoder.identity)
        main = substrate.main_emotion
        self_referential = substrate.self_referential_emotion

        # Constructed through `__init__` so every setting is validated exactly as at birth, on
        # a throwaway generator so the caller's generator is not advanced by draws that are
        # then discarded; then every earned part is put back over what birth made.
        orchestrator = cls(reasoner=reasoner, substrate=substrate, rng=np.random.default_rng(0),
                           monitor=monitor, temperament_scale=temperament_scale,
                           moment_scale=moment_scale, content_encoder=encoder)
        orchestrator._rng = rng or np.random.default_rng()
        substrate.main_emotion = main
        substrate.self_referential_emotion = self_referential
        orchestrator._cycle, orchestrator._consolidation = reward_persistence.from_dict(
            payload["reward"])
        orchestrator._log = DeltaLog.from_records(payload["qc_log"])
        orchestrator._meter = DeltaMeter.from_state(payload["meter"])
        orchestrator._reflex = AmplitudeReflex.from_state(payload["reflex"])
        temperament = payload["temperament"]
        if temperament is not None and (len(temperament) != 3 or not all(
                np.isfinite(value) for value in temperament)):
            raise ValueError(f"a saved temperament must be three finite numbers or null, "
                             f"got {temperament!r}; refused")
        orchestrator._temperament = (None if temperament is None
                                     else PADCoordinate(*map(float, temperament)))
        orchestrator._unread = int(payload["unread"])

        saved_state = State(payload["state"])
        in_genesis = saved_state is State.GENESIS
        orchestrator._machine = StateMachine(State.GENESIS if in_genesis else State.IDLE)
        orchestrator._cycle.discard_pending()
        orchestrator._conversation_start = len(substrate)
        orchestrator._carry_prediction_due = not in_genesis   # a restart ends any conversation
        # Derived views, rebuilt in the order she wrote: during genesis only #3 has ingested
        # (its thoughts); after it, both instances have seen everything.
        if in_genesis:
            orchestrator._monologue.ingest(substrate)
        else:
            orchestrator._ingest()
        orchestrator.restored_from_backup = fell_back
        # 7DS reads her whole substrate from the restored log, as it would after any step (D-7DS).
        orchestrator.last_regulation = orchestrator._guard.assess(orchestrator._log) if len(orchestrator._log) else None
        return orchestrator

    # ── Observation ─────────────────────────────────────────────────────────

    @property
    def state(self) -> State:
        return self._machine.state

    @property
    def substrate(self) -> Substrate:
        return self._substrate

    @property
    def log(self) -> DeltaLog:
        return self._log

    @property
    def cycle(self) -> SelfRewardCycle:
        return self._cycle

    @property
    def consolidation(self) -> EmotionalConsolidation:
        return self._consolidation

    # Read-only handles for observers. They return objects this instance already
    # holds and compute nothing; they exist so a display does not have to reach
    # for private names, which would couple it to spellings that carry no
    # contract. `SevenDS.assess` is a pure read of the delta log and assigns
    # nothing to instance state, so an observer calling it cannot perturb a run.
    #
    # Nothing in `nyrel/` reads these. They are an export seam, and that is the
    # decision rather than an omission.

    @property
    def conversational(self) -> EALInstance:
        """Micro-AI #2's EAL instance — its cluster space and view position."""
        return self._conversational

    @property
    def monologue(self) -> EALInstance:
        """Micro-AI #3's EAL instance — the self-referential side."""
        return self._monologue

    @property
    def guard(self) -> SevenDS:
        """The 7DS layer. `assess` is side-effect-free; `retrieval_bias` scores
        without filtering. Neither mutates the instance."""
        return self._guard

    @property
    def temperament(self) -> PADCoordinate | None:
        """Q1 temperament — drawn once at birth, or None when no magnitude was set."""
        return self._temperament

    @property
    def unread(self) -> int:
        """How many decisions had NO read reaction and fell back to her current emotion.

        Q1: "if reading fails: reflexes and randomness, and tell the lead". This is the
        telling. Zero on a working reader; anything else is to be reported, not absorbed."""
        return self._unread

    # ── Shared machinery ────────────────────────────────────────────────────

    def _react(self, text: str) -> PADCoordinate | None:
        """Her read reaction to `text` (Q1), counting the times there was none."""
        reaction = self._reasoner.react(text)
        if reaction is None:
            self._unread += 1
        return reaction

    def _variation(self) -> PADCoordinate | None:
        """Temperament plus this moment's variation (Q1), or None when neither is set.

        Returned unweighted. `decide` puts it on the unfamiliar share, so it is weighted by
        novelty there, alongside the read reaction."""
        moment = (
            None if self._moment_scale is None
            else PADCoordinate(*self._rng.normal(0.0, self._moment_scale, 3))
        )
        parts = [part for part in (self._temperament, moment) if part is not None]
        if not parts:
            return None
        total = parts[0]
        for part in parts[1:]:
            total = total + part
        return total

    def _write(
        self,
        content: str,
        pad: PADCoordinate,
        origin: Origin,
        amplitude: float | None,
        opening: object,
        self_reference: float | None,
        reaction: PADCoordinate | None,
    ) -> None:
        """Write one item, weighted by how much it changed her (§7, R8).

        Two separately measured values go onto the item (D3): the weight, computed
        here from the QC delta, and `self_reference`, measured by the caller from the
        item's words against her memory (None for no evidence). Neither enters the
        other; no constant mixes them.

        Probed against the *projected* state — the one including this write's own
        content — rather than the state just before it. A write always adds
        content, so the question "how much did the substrate change because of
        this" has a non-trivial answer even when the emotional coordinate has
        not moved at all. No origin prior and no pull reach the weight (R8);
        `amplitude` is None for anything not heard.

        **How new this write is (B3, B4)** is measured here, for every write alike: one
        minus her memory match for these words, asked before they are written
        (`substrate.relevance.held` — meaning and feeling, the closest memory). It joins
        the state the QC delta measures, so it is in the projected state the weight is
        probed against too, and it is counted into the store's total only once the item
        is actually written.
        """
        content_vector = self._content_encoder.sparse_content(content)
        fresh = 1.0 - held(content_vector, reaction, self._substrate.items)
        probe = self._meter.measure(
            opening,
            self._substrate.projected_snapshot(content_vector, newness=fresh),
            update=False,
        )
        weight = self_referentiality_weight(probe.magnitude, resting_baseline(self._log))
        self._substrate.write(
            content, pad, weight, origin, amplitude, content_vector=content_vector,
            self_reference=self_reference, reaction=reaction,
        )
        self._substrate.add_newness(fresh)
        self._step_written.append(pad)          # the emotions written at this step, for 7DS

    def _self_reference(self, text: str) -> float | None:
        """R6: how much `text` is about her, measured against her memory — None if no evidence."""
        return measured_self_reference(
            self._content_encoder.sparse_content(text), self._substrate.items)

    @staticmethod
    def _turns(items) -> list[Turn]:
        """Memory as turns, each in its role by known source (R3). No labels."""
        return [Turn(text=item.content, hers=item.origin.hers) for item in items]

    def _conversation(self, utterance: str) -> list[Turn]:
        """R3's immediate memory: this conversation, both sides, then what was just said.

        Only the conversation's words — the lead's and her replies. Her thoughts during a
        silence stay in her own world (R9) and are not part of it. No count limits it; the
        context window alone can, in `nyrel.llm.turns` (D2).
        """
        spoken = [item for item in self._substrate.items[self._conversation_start:]
                  if item.origin in (Origin.LEAD, Origin.EAL_CONVERSATIONAL)]
        conversation = self._turns(spoken) + [Turn(text=utterance, hers=False)]
        return self._with_carry(conversation)

    def _carry_window(self):
        """The reasoner's window test, `(fits(turns, room), count(text))`, or None when its
        backend cannot measure a prompt in tokens (the stub tier): then nothing is carried,
        rather than carried without a limit."""
        window = getattr(self._reasoner, "carry_window", None)
        return None if window is None else window()

    def _with_carry(self, conversation: list[Turn]) -> list[Turn]:
        """L1: her earlier exchanges with the lead before this conversation, chosen by rule B
        (`nyrel.runtime.carry`), then the conversation. Chosen at the conversation's first reply,
        and chosen again, by the same rule, whenever it plus the conversation no longer fits
        (LL.3), so the window never drops carried turns by age."""
        window = self._carry_window()
        if window is None:
            return conversation
        fits, _ = window
        same = self._carried_for == self._conversation_start
        if same and fits(list(self._carried) + conversation, 0):
            return list(self._carried) + conversation
        candidates = carry_rule.exchanges(self._substrate.items, before=self._conversation_start)
        kept, record = carry_rule.select(candidates, lambda trial: fits(trial + conversation, 0))
        self._carried = carry_rule.turns_of(kept)
        self._carried_for = self._conversation_start
        record["reason"] = "no longer fits" if same else "conversation starts"
        self.last_carry = record
        return list(self._carried) + conversation

    def take_carry_prediction(self) -> list[Turn]:
        """LL.6: the carry her next conversation will most likely use, once per D2 exit (or
        restore), for the backend to pre-compute while nothing waits on it. Empty when nothing is
        due, nothing can be measured, or there is nothing to carry. Taking it clears the flag."""
        if not self._carry_prediction_due:
            return []
        self._carry_prediction_due = False
        window = self._carry_window()
        if window is None or self._machine.state is not State.IDLE:
            return []
        fits, count = window
        return carry_rule.predicted(self._substrate.items, fits, count)

    def prepare_carry(self) -> int | None:
        """LL.6, run by the worker as its own step: the due prediction handed to the reasoner to
        pre-compute (no vector). Returns the tokens the snapshot holds, or None when nothing was
        due or the backend keeps no snapshot. Changes nothing she is given (see the backend)."""
        turns = self.take_carry_prediction()
        prepare = getattr(self._reasoner, "prepare_carry", None)
        if not turns or prepare is None:
            return None
        return prepare(turns)

    def _relevance(self) -> list[float]:
        """D6: every memory's relevance to what was last on her mind (the newest item)."""
        return relevance_to_newest(self._substrate.items)

    def _surface(self, scores) -> list[MemoryItem]:
        """D6: the memories that surface for a thought — those scoring above the measured
        noise floor. `scores` is relevance, or relevance biased by 7DS or by silence
        pressure; the floor is the one measured for the content encoder in use. `_think`
        takes her own lines from these and puts them in the order she wrote them (B1), so the
        order returned here decides nothing."""
        return above_floor(self._substrate.items, scores, self._relevance_floor)

    def _think(self, surfaced, opening: object, kind: str) -> Reasoned:
        """One thought by Micro-AI #3 (R7): steered by her self-referential emotion as a
        vector only; her emotion after it DECIDED by #3's own EAL from what she thought —
        measured, where it used to be the model's own reported guess. Written with no
        loudness (R8). Logged to the monitor if one is attached (R9), and nowhere else.

        Raises what the reasoner raises (`EmissionError` on an empty thought) before
        anything moves or is written, so a refused thought leaves no trace.

        **The base a thought's emotion is decided from is her consolidated pattern — the
        same base a reply's is — never the previous thought's output** (fixed 2026-10-01).
        `decide` adds the orienting reflex (unfamiliarity raises arousal) to the base it is
        handed. The first revision wiring handed it the self-referential emotion and then
        stored the result back as the self-referential emotion, so the reflex was added to
        its own output every pass: measured, arousal went 0.04 -> 0.54 -> 0.93 -> 0.99 in
        three thoughts and stayed there, whatever she thought. A reply never had this
        problem because its base is `consolidation.coordinate`, which a decision does not
        overwrite. One base for both Micro-AIs also keeps a single quantity called "her
        current emotion" (the bounded readout rule); what differs between them is the
        memory view each one's EAL reads, which is where §8 puts the difference.

        **#3 sees each thought as soon as it is written.** Its EAL used to ingest only when
        genesis was over, so within genesis every thought was matched against nothing
        (confidence exactly 0.0 on every pass, measured) and could never be recognised as
        resembling an earlier one. Settling that cannot depend on what she thinks is not
        settling.

        **What she thinks from is ONE STREAM of her own text** (B1; approved for production
        by the lead, 2026-10-13). Of the memories that surfaced, the ones that are HERS —
        her earlier thoughts and her own replies, by known source — are handed over in the
        order she wrote them, and the reasoner gives them to the model as plain text with no
        role marker. Two things follow, both flagged in the influence register:

        * *Which* of her lines are in front of her is still decided by what surfaces (D6's
          measured floor, 7DS's bias under drift, silence pressure). Biasing what surfaces is
          the only lever the safety layer has (§13), so the stream is "her own lines that
          surfaced, in written order", not "everything she ever wrote". While everything of
          hers surfaces — as in genesis — the two are the same stream.
        * The lead's words never enter a thought's prompt. Without a role marker nothing says
          whose they are, and she then speaks as the lead (pilot, 2026-10-10). What the lead
          said reaches her thinking through her own reply to it, and through her emotion.

        The ORDER the surfacing returns (by relevance) no longer reaches any prompt.
        """
        steering = self._substrate.self_referential_emotion
        stream = sorted((item for item in surfaced if item.origin.hers),
                        key=lambda item: item.sequence)
        reasoned = self._reasoner.think(self._turns(stream), steering)
        self_reference = self._self_reference(reasoned.text)
        # Q1, extended to Micro-AI #3 (the ruling speaks of the lead's sentence; a thought
        # has none): her reaction to her own thought, read with no vector applied. It costs
        # one more pass over the thought, and nothing is waiting on a thought.
        applied = self._monologue.decide(
            reasoned.text, self._consolidation.coordinate, None, self_reference,
            reaction=self._react(reasoned.text), variation=self._variation())
        # Coordinate before write, per §7 direction 1 (see run_genesis).
        self._substrate.self_referential_emotion = applied.pad
        self._step_applied = applied.pad        # the emotion this step decided, for 7DS
        self._write(reasoned.text, applied.pad, Origin.EAL_MONOLOGUE, None, opening,
                    self_reference, applied.reaction)
        self._monologue.ingest(self._substrate)
        if self._monitor is not None:
            self._monitor(kind, reasoned.text)
        return reasoned

    def _close_turn(self, opening: object, tag: StateTag,
                    *, measures_arrival: bool = False):
        """Measure and log the full-turn delta, with both coordinates (§10, §13).

        Returns the whole delta: convergence needs its raw magnitude, while the
        log and §7's weighting need the normalised one.

        **Recorded before any convergence check reads the log, deliberately.**
        `check_convergence` specified the opposite ordering for most of this
        project's life, on the reasoning that a delta inside its own baseline is
        judged partly against itself. Measured, that reasoning is wrong and the
        ordering it asked for destroys the mechanism — see §18.37. Do not
        "correct" this to check-first without re-running that measurement.

        `measures_arrival` marks a delta that measured state *arriving* rather
        than changing, and is supplied by the caller because only the caller can
        see the store as it stood when the pass opened. It changes nothing about
        what is recorded — see `DeltaEntry.measures_arrival` and
        `convergence.raw_resting_baseline` for what it does change.
        """
        # Named rather than taken twice: the closing snapshot is the one the
        # meter already measures against, and its self-referentiality mean is
        # already computed inside it, so recording the value costs nothing on
        # the turn path.
        closing = self._substrate.snapshot()
        delta = self._meter.measure(opening, closing)
        self._log.record(
            delta,
            tag,
            main_emotion=self._substrate.main_emotion,
            self_referential_emotion=self._substrate.self_referential_emotion,
            self_referentiality_mean=closing.self_referentiality_mean,
            measures_arrival=measures_arrival,
            consolidation=self._consolidation.coordinate,
            applied=self._step_applied,
            written=tuple(self._step_written),
        )
        self._begin_step()
        # D-7DS: watched after EVERY step, whatever the mode, on the live values just logged —
        # and reported, pull or no pull (S5).
        self.last_regulation = self._guard.assess(self._log)
        SEVENDS_LOG.info(describe(self.last_regulation, SEVENDS_MODES.get(tag, "active")))
        return delta

    def _begin_step(self) -> None:
        """Forget what the previous step decided and wrote; a refused step leaves nothing."""
        self._step_applied = None
        self._step_written = []

    def _biased(self, scores: list[float]) -> list[float]:
        """7DS's retrieval bias on these scores, from its latest reading (D-7DS). Exactly the
        scores while the pull is off (S5), at zero strength, and before there is any reading."""
        if not config.SEVENDS_PULL or self.last_regulation is None:
            return scores
        return [score for _, score in self._guard.retrieval_bias(
            self.last_regulation, self._substrate.items, relevance=scores)]

    def _ingest(self) -> None:
        self._conversational.ingest(self._substrate)
        self._monologue.ingest(self._substrate)

    def _consolidate(self, contributions: tuple[tuple[int, float], ...]) -> None:
        emotions = {item.sequence: item.pad for item in self._substrate.items}
        credited = self._cycle.credited(contributions, emotions)
        coordinate = self._consolidation.consolidate(credited)
        self._substrate.main_emotion = coordinate

    # ── Genesis (§6 Phase 0) ────────────────────────────────────────────────

    def run_genesis(self, max_iterations: int = 64) -> "GenesisOutcome":
        """Iterate the self-referential loop until the QC delta converges.

        Micro-AI #3 does not run here — its writes would move the substrate that
        genesis convergence is measuring (§9). It starts at convergence, when the
        measurement is already complete.

        `max_iterations` is a runaway guard for a caller, not a convergence
        rule: §6 requires convergence be measured, never counted, and a genesis
        that fails to converge is a legitimate outcome the design allows. It
        bounds *attempts*, because a refused pass costs a model call like any
        other and an unbounded retry against a model that refuses everything is
        the runaway this guard exists to stop.

        Returns the count **and** whether it converged. An `int` alone could not
        tell the two apart when they coincide: converging on the last permitted
        iteration and never converging at all both returned `max_iterations`,
        which left three rows of §18.27's scale table unreadable after the fact.

        **A refused emission ends the pass, not the run.** The seam refuses an
        emission that is not usable — an empty one, a stray markup, a thought running past one
        line (before R7, also a coordinate off the stated scale) — and that refusal was reaching here as an unhandled
        exception out of a loop, so one bad pass in fifty aborted a genesis that
        was otherwise proceeding. Refusing the *item* is what the check is for;
        ending the *run* was a side effect of where the exception was raised
        rather than a decision anyone made.

        A refused pass produced nothing, and is treated as nothing:

        * Nothing is written. The refusal is raised out of the reasoner's `think`, before the
          coordinate moves and before `_write`, so there is no partial pass to
          undo — the substrate is untouched by construction, not by rollback.
        * No delta is measured, recorded or logged, so the pass contributes
          nothing to the resting baseline that later convergence checks compare
          against. A refused pass must not read as a small change; a small
          change is evidence about settling, and this is the absence of
          evidence.
        * It does not increment `iterations`. Convergence is measured off the
          delta series, which the pass never joined.

        It is counted, twice over and on purpose: in `GenesisOutcome.refusals`
        for this run, and by kind on the reasoner, which counts at the seam
        where the cause is still legible. A rising empty-emission rate is a real
        measurement about the model and must not be swallowed by the handling.
        """
        if self._machine.state is not State.GENESIS:
            raise ValueError("genesis runs once, before any other state")

        iterations = 0
        refusals = 0
        for _attempt in range(max_iterations):
            # **Nothing yet, so this pass will measure state arriving rather
            # than changing (§18.88).** Read off the store itself — "there is
            # nothing here" — rather than off a loop counter, because the reason
            # this pass is different is that it has no prior state to differ
            # from, not that it happens to come first. The delta is still
            # measured, recorded and logged in full; the flag governs only
            # whether it joins the distribution of change magnitudes that
            # convergence compares against. See `raw_resting_baseline`.
            arriving = not self._substrate.items
            self._begin_step()
            opening = self._substrate.snapshot()
            # Her own previous passes that resemble her last one (D6), as one stream in the
            # order she wrote them (B1); the first pass has none and begins from nothing
            # (R2, R14: no authored text — the model's own beginning-of-text token, where
            # it was the template's opener while thinking was a role turn).
            try:
                self._think(self._surface(self._biased(self._relevance())), opening, "genesis")
            except EmissionError:
                # Caught around the thought alone. `_think` raises before anything
                # moves or is written, so "the pass did not happen" stays true rather
                # than becoming "the pass half happened".
                #
                # Swallowed here, not silenced: the reasoner counted it by cause at
                # the seam before raising, and `refusals` carries it out of this run.
                # Nothing is logged in its place, because a refused pass has no delta
                # and inventing one is the whole error.
                refusals += 1
                continue
            iterations += 1

            # (Inside `_think`: the coordinate moves *before* the write it caused, §7
            # direction 1, and the pass is written as her thinking — EAL_MONOLOGUE, no
            # loudness (R8), no origin prior or pull on its weight.)

            self._close_turn(
                opening, StateTag.GENESIS_ITERATION, measures_arrival=arriving
            )
            # B3: one low pass is not settling. The lows must hold, for a run whose
            # length is read from the log itself (`qc.convergence.Settling`).
            if settled(self._log, config.CONVERGENCE_K_GENESIS).settled:
                self._machine.fire(Event.GENESIS_CONVERGED)
                self._ingest()
                return GenesisOutcome(
                    iterations=iterations, converged=True, refusals=refusals
                )

        return GenesisOutcome(
            iterations=iterations, converged=False, refusals=refusals
        )

    # ── Active conversation (§6 Phase 1) ────────────────────────────────────

    def take_turn(self, utterance: str, amplitude: float, *, defer_reply: bool = False) -> TurnResult:
        """One conversational turn. `utterance` is the lead's words as heard (R4).

        `defer_reply` (the listening loop; the lead's decision of 2026-10-22): his words are
        written now, and her reply only by `finish_turn`, as far as she actually said it. Left
        False, both are written at once, as they always were."""
        self._refuse_while_voicing()
        # E3 (2026-10-19): a measured input is validated where it enters, before ANYTHING about
        # her moves — refused, never clamped. Measured by the audit: one NaN loudness, let past
        # this point, poisoned the loudness scale, refused every later turn and was saved.
        if not (isinstance(amplitude, (int, float)) and math.isfinite(amplitude) and amplitude >= 0.0):
            raise ValueError(f"loudness {amplitude!r} is not a finite non-negative measurement; refused "
                             f"before anything about her moved")
        # A new conversation begins whenever she comes to one from genesis or idle; a
        # silence that ends in the lead speaking again is the same conversation (R3).
        if self._machine.state in (State.GENESIS, State.IDLE):
            self._conversation_start = len(self._substrate)
            self._carry_prediction_due = False
        if self._machine.can(Event.USER_INPUT):
            self._machine.fire(Event.USER_INPUT)

        opening = self._substrate.snapshot()

        # R6: how much this is about her, MEASURED against her memory. None — absent,
        # not zero — when there is no memory to measure it against.
        self_reference = self._self_reference(utterance)

        # RER reflex: high amplitude relative to what this instance has heard
        # nudges arousal (§15). Handed to `decide` as a pre-saturate arousal
        # bias rather than added to the result here — §8's novelty emotion and
        # §15's amplitude spike are the same mechanism, and both belong before
        # the single `saturate` that bounds the coordinate. The orchestrator
        # does not construct a coordinate; producing one is EAL's (§8).
        self._begin_step()
        spike = self._reflex.arousal_increment(amplitude)
        applied = self._conversational.decide(
            utterance,                                      # the sentence as heard (R5)
            self._consolidation.coordinate,
            amplitude,
            self_reference,                                 # measured, or absent (R6)
            balances=self._cycle.ledger.totals,
            balance_scale=self._cycle.ledger.balance_scale,
            arousal_bias=spike,
            # Q1: her reaction to the sentence as she takes it in, read with NO vector
            # applied, and her temperament plus the moment's variation (absent unless set).
            reaction=self._react(utterance),
            variation=self._variation(),
        )

        self._step_applied = applied.pad        # the emotion this turn decided, for 7DS
        try:
            # The conversation in its roles, steered by the applied emotion as a vector
            # only — no frame, no numbers, no request for anything back (R2, R3, R7).
            reasoned = self._reasoner.reply(self._conversation(utterance), applied.pad)
        except GenerationAborted:
            # **Interrupted while her reply was still being generated** (the lead's decision of
            # 2026-10-22: an interrupted turn stores his words as heard, and her reply up to
            # where she was actually cut off). She had said nothing yet, so only his words are
            # stored; the turn is otherwise a turn — her emotion on hearing him, the step
            # measured and logged — and the abort still reaches the caller.
            self._hear(utterance, amplitude, applied, opening, self_reference)
            self._answer(None, applied, opening)
            raise
        except Exception:
            # A turn that never completed has no outcome, so the decision still
            # outstanding from last turn has nothing to be scored against. Left
            # in place it would settle against the *next* turn instead.
            self._cycle.discard_pending()
            raise

        self._hear(utterance, amplitude, applied, opening, self_reference)
        if defer_reply:
            # Two-phase (the listening loop): her reply is written by `finish_turn`, once the
            # voice knows how much of it she actually said.
            self._pending_reply = (reasoned.text, applied, opening)
            return TurnResult(state=self._machine.state, applied=applied, response=reasoned.text,
                              reward=None, magnitude=None)
        reward, delta = self._answer(reasoned.text, applied, opening)
        return TurnResult(
            state=self._machine.state,
            applied=applied,
            response=reasoned.text,
            reward=reward,
            magnitude=delta.magnitude,
        )

    def finish_turn(self, spoken: str) -> TurnResult:
        """The second phase of a deferred turn: her reply AS FAR AS SHE ACTUALLY SAID IT (the lead's
        decision of 2026-10-22). `spoken` is all of it, the part played before he cut her off,
        or "" when she said nothing; it must be the beginning of the reply she generated — this
        stores what she said, never anything else."""
        if self._pending_reply is None:
            raise RuntimeError("no reply is waiting to be finished")
        text, applied, opening = self._pending_reply
        said = spoken.strip()
        if said and not text.strip().startswith(said):
            raise ValueError("refused: that is not what she began to say; only the beginning of her "
                             "own reply can be stored as what she said")
        self._pending_reply = None
        reward, delta = self._answer(said or None, applied, opening)
        return TurnResult(state=self._machine.state, applied=applied, response=said, reward=reward,
                          magnitude=delta.magnitude)

    def _refuse_while_voicing(self) -> None:
        if self._pending_reply is not None:
            raise RuntimeError("her reply is still being voiced: finish_turn first, so her memory "
                               "stays in the order things happened")

    def _hear(self, utterance, amplitude, applied, opening, self_reference) -> None:
        """His words, written as heard, with her emotion on hearing them."""
        # Coordinate before write, per §7 direction 1 — see run_genesis.
        self._substrate.main_emotion = applied.pad

        # §6 step 3, second clause: the self-referential side updates in proportion to how
        # self-referential the input is — now MEASURED (R6) where Micro-AI #1 used to grade
        # it. With no evidence (None) it does not move: no evidence, no update. For a blend
        # that is numerically the same as a weight of 0; the difference matters only where
        # the maths makes one (the masked query slot above).
        if self_reference is not None:
            self._substrate.self_referential_emotion = (
                self._substrate.self_referential_emotion.blend(applied.pad, self_reference))

        self._write(utterance, applied.pad, Origin.LEAD, amplitude, opening, self_reference,
                    applied.reaction)

    def _answer(self, text, applied, opening):
        """Her reply (None when she said nothing), then the turn's settling, measure and record."""
        if text:
            # Her reply has no measured loudness — the output level is not measured — so it
            # stores none (R8). Before the revision it carried the lead's amplitude. Its own
            # self-reference is measured from its own words against her memory as it now
            # stands (D3) — the lead's sentence, just written, is part of that memory.
            # Her spoken reply is not read (Q1 decides on what she takes in, and a reading here
            # would hold the voice up), so it stores no reaction — absent, not zero.
            self._write(text, applied.pad, Origin.EAL_CONVERSATIONAL, None, opening,
                        self._self_reference(text), None)

        reward = self._cycle.settle(applied.pad)
        if reward is not None:
            self._consolidate(reward.contributions)

        delta = self._close_turn(opening, StateTag.NORMAL_TURN)
        self._ingest()
        self._cycle.record_decision(applied, new_item_id=len(self._substrate) - 1)
        return reward, delta

    # ── Silence escalation (§6 Phase 2) ─────────────────────────────────────

    def escalate_silence(self) -> bool:
        """One escalation attempt. Returns True once escalation has converged.

        Convergence reuses §10's check rather than counting attempts, so the
        give-up point is measured from the instance's own history.
        """
        self._refuse_while_voicing()
        if self._machine.state is State.ACTIVE:
            self._machine.fire(Event.SILENCE_DETECTED)
            # **The conversation has stopped, so the outstanding prediction has
            # no valid outcome left.** §11 scores a decision one turn later
            # against the instance's own coordinate — but escalation moves
            # `main_emotion` on every attempt, and idle monologue runs after it,
            # so a decision left pending here settles against a coordinate that
            # activity it was never about had displaced. Measured before fixing:
            # a decision recorded on turn 4 survived three escalation attempts
            # and five idle ticks, and `main_emotion` moved in between.
            #
            # Same principle as §18.33's failed-turn case: a prediction about a
            # conversational turn has no outcome once there is no conversation.
            # Discarded at the transition rather than at each attempt, so the
            # rule is "the conversation ended", not "escalation happened again".
            self._cycle.discard_pending()
        if self._machine.state is not State.SILENCE_WAITING:
            raise ValueError("silence escalation runs only from SILENCE_WAITING")

        self._begin_step()
        opening = self._substrate.snapshot()

        # **Escalation pressure is elapsed time, not an attempt count.** §6 asks
        # for "a distinct marker per consecutive attempt rather than a flat
        # zero", and the obvious implementation is a branch on the count —
        # `if attempt == 1 ... elif attempt == 2` — which is a discrete switch
        # between behavioural modes producing scripted-equivalent output, in a
        # system whose central claim is that it has neither.
        #
        # So there is no count. `_silence_attempts` was deleted along with this
        # change, and that deletion is the verification: **a branch cannot be
        # written on a value that does not exist.** What remains is a continuous
        # quantity that biases what surfaces, exactly as 7DS does.
        #
        # The quantity is the elapsed seconds since the last conversational
        # turn, which §10 already specifies the log's timestamps are for —
        # duration reconstructed from the record rather than injected as a clock
        # fact. Saturating into [0, 1), so it has no ceiling to cross.
        pressure = self._silence_pressure()

        # Bias toward the instance's own material as the silence lengthens.
        # Not authored: §13 already establishes that an instance with no
        # external referent has only its own material to work from, and a
        # lengthening silence *is* the loss of external referent. Blended from
        # RELEVANCE by `pressure` (D6; it was blended from "every item equal"
        # while a thought read a fixed count), so at zero pressure this is
        # exactly relevance to what was just said and there is no mode to
        # switch out of.
        scores = [
            (1.0 - pressure) * relevance + pressure * item.self_referentiality
            for item, relevance in zip(self._substrate.items, self._relevance())
        ]
        # **She thinks; she does not speak (R9).** Before the revision escalation
        # called `respond` on the ground that its output was spoken — yet the method
        # returned only a bool, so the text never reached the voice anyway (inventory,
        # 2026-09-24). R9 makes that the rule: silence thinking stays in her own world
        # and never enters the voice pipeline on its own; she meets the world only
        # through the lead's voice. So this is Micro-AI #3 thinking over what surfaces,
        # stored with no loudness (R8), logged to the monitor if attached, and its
        # emotional effect decided by #3's own EAL rather than reported by the model
        # (R7). SUPERSEDES §6 Phase 2 and §9 on spoken escalation — to be recorded.
        self._think(self._surface(self._biased(scores)), opening, "silence")

        self._close_turn(opening, StateTag.SILENCE_ATTEMPT)
        if settled(self._log, config.CONVERGENCE_K_SILENCE).settled:
            self._machine.fire(Event.ESCALATION_CONVERGED)
            self._carry_prediction_due = True        # the D2 exit: the exchanges are final (LL.6)
            return True
        return False

    def _silence_pressure(self) -> float:
        """How long the user has been quiet, saturating into [0, 1).

        Measured from the QC log rather than counted: the elapsed seconds since
        the most recent `NORMAL_TURN` entry, over that plus a scale, so the
        value rises continuously and never arrives. Zero when a turn has just
        happened, which makes the escalation bias vanish rather than switch off.

        Returns 0.0 when no conversational turn has ever happened — an instance
        escalating out of genesis has no silence to measure, and that is a
        structural fact rather than a measurement of no silence.
        """
        turns = self._log.with_tag(StateTag.NORMAL_TURN)
        if not turns:
            return 0.0
        elapsed = max(0.0, time.time() - turns[-1].timestamp)
        return elapsed / (elapsed + config.SILENCE_PRESSURE_SCALE)

    # ── Idle self-growth (§6 Phase 2, §9) ───────────────────────────────────

    def idle_tick(self) -> float:
        """One Micro-AI #3 monologue cycle. Writes to the self-referential side."""
        self._refuse_while_voicing()
        if self._machine.state is not State.IDLE:
            raise ValueError("idle monologue runs only in IDLE")

        self._begin_step()
        opening = self._substrate.snapshot()
        # 7DS biases what surfaces, starting from relevance to what was last on her mind (D6)
        # and blending toward counterbalancing material as drift rises — from its reading of
        # the whole substrate after the last step (D-7DS).
        # **What 7DS can still do, since thinking became a stream (2026-10-13).** Its bias
        # decides WHICH of her lines stand above the floor and so are in front of her; it
        # no longer decides where they sit, because her lines are given in the order she
        # wrote them (B1). Before, the highest-biased items sat nearest her next words and
        # were the last to leave a full context; that half of the lever is gone, and with
        # it the old inversion risk this comment used to warn about (descending against
        # ascending). Reported to the lead as a consequence of the ruling, not decided here.

        # Her own lines that surfaced, as one stream (B1), steered by her self-referential
        # emotion as a vector only (R7); #3's own EAL decides where the thought leaves
        # her. Logged to the monitor if attached, never voiced (R9).
        self._think(self._surface(self._biased(self._relevance())), opening, "idle")

        delta = self._close_turn(opening, StateTag.IDLE_MONOLOGUE)
        self._ingest()
        return delta.magnitude
