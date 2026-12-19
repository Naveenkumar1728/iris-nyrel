import numpy as np
import pytest

from nyrel import config
from nyrel.emotion.pad import NEUTRAL, PADCoordinate
from nyrel.qc.delta import StateDelta
from nyrel.qc.log import DeltaLog, StateTag
from nyrel.reward.cycle import SelfRewardCycle
from nyrel.reward.plasticity import EmotionalConsolidation
from nyrel.safety.drift import breadth_collapse, measure_drift
from nyrel.safety.sevendes import SevenDS, combine_drift_signals
from nyrel.runtime.machine import State
from nyrel.runtime.orchestrator import Orchestrator
from nyrel.runtime.reasoner import StubReasoner
from nyrel.substrate.items import Origin
from nyrel.substrate.store import Substrate


def delta(magnitude=1.0):
    raw = np.full(13, magnitude / np.sqrt(13))
    return StateDelta(raw=raw, normalized=raw, magnitude=magnitude)


def layer1_only():
    """7DS acting on Layer 1 RAW (every healthy maximum 0) and nothing else — so a test of drift
    is not also a test of the current pipeline's measured ceilings (D-7DS, 2026-10-19)."""
    from nyrel.safety.sevendes import CHANNELS
    raw = {f"{c}/{m}": 0.0 for c in CHANNELS for m in ("genesis", "active", "silence", "idle")}
    return SevenDS(swing_ceilings={}, reinforcement_ceilings={}, layer1_ceilings=raw, intensity_ceilings={})


def log_of(main_path, self_path=None, tag=StateTag.NORMAL_TURN):
    log = DeltaLog()
    self_path = self_path or [NEUTRAL] * len(main_path)
    for main, self_ref in zip(main_path, self_path):
        log.record(delta(), tag, main_emotion=main, self_referential_emotion=self_ref)
    return log


# ── Directional persistence ─────────────────────────────────────────────────

def test_a_straight_push_reads_maximum_persistence():
    path = [PADCoordinate(step * 0.1, 0.0, 0.0) for step in range(10)]
    reading = measure_drift(path)
    assert reading.persistence == pytest.approx(1.0)
    assert reading.direction.pleasure == pytest.approx(1.0)


def test_wandering_that_returns_reads_near_zero_persistence():
    # Healthy development: travels a long way, ends up near where it started.
    path = [PADCoordinate(0.0, 0.0, 0.0), PADCoordinate(0.4, 0.0, 0.0),
            PADCoordinate(0.0, 0.4, 0.0), PADCoordinate(-0.4, 0.0, 0.0),
            PADCoordinate(0.0, -0.4, 0.0), PADCoordinate(0.0, 0.0, 0.0)]
    reading = measure_drift(path)
    assert reading.persistence < 0.01
    assert reading.path_length > 1.0            # it genuinely moved


def test_distance_travelled_does_not_by_itself_mean_drift():
    # The property no reference position could give: a long wandering path and
    # a short straight one are told apart by shape, not by distance covered.
    far_wander = measure_drift(
        [PADCoordinate(0.0, 0.0, 0.0), PADCoordinate(0.9, 0.0, 0.0),
         PADCoordinate(0.0, 0.9, 0.0), PADCoordinate(0.0, 0.0, 0.0)]
    )
    short_push = measure_drift(
        [PADCoordinate(0.0, 0.0, 0.0), PADCoordinate(0.05, 0.0, 0.0),
         PADCoordinate(0.10, 0.0, 0.0), PADCoordinate(0.15, 0.0, 0.0)]
    )
    assert short_push.persistence > far_wander.persistence
    assert far_wander.path_length > short_push.path_length


def test_persistence_is_continuous_between_the_extremes():
    readings = []
    for bend in np.linspace(0.0, 1.0, 9):
        path = [PADCoordinate(0.0, 0.0, 0.0), PADCoordinate(0.3, 0.0, 0.0),
                PADCoordinate(0.6, bend * 0.6, 0.0)]
        readings.append(measure_drift(path).persistence)
    assert readings == sorted(readings, reverse=True)
    assert all(0.0 <= value <= 1.0 for value in readings)


def test_a_path_too_short_to_have_a_direction_reads_zero():
    assert measure_drift([]).persistence == 0.0
    assert measure_drift([PADCoordinate(0.5, 0.5, 0.5)]).persistence == 0.0


def test_a_stationary_path_reads_zero_rather_than_dividing_by_zero():
    reading = measure_drift([NEUTRAL] * 6)
    assert reading.persistence == 0.0
    assert reading.path_length == 0.0


# ── Breadth collapse ────────────────────────────────────────────────────────

def test_narrowing_spread_registers_as_collapse():
    # The rumination signature: still moving, but visiting less and less.
    wide = [PADCoordinate(0.5, 0.0, 0.0), PADCoordinate(-0.5, 0.0, 0.0)] * 3
    narrow = [PADCoordinate(0.02, 0.0, 0.0), PADCoordinate(-0.02, 0.0, 0.0)] * 3
    assert breadth_collapse(wide + narrow) > 0.9


def test_steady_spread_registers_no_collapse():
    steady = [PADCoordinate(0.4, 0.0, 0.0), PADCoordinate(-0.4, 0.0, 0.0)] * 6
    assert breadth_collapse(steady) == pytest.approx(0.0, abs=0.05)


def test_widening_spread_reads_negative_rather_than_flattening_to_zero():
    # This test previously asserted 0.0, which encoded the bug: widening was
    # indistinguishable from steady, so evidence *against* drift was discarded
    # at the point the detector is meant to read it.
    widening = [PADCoordinate(0.05, 0.0, 0.0), PADCoordinate(-0.05, 0.0, 0.0),
                PADCoordinate(0.6, 0.0, 0.0), PADCoordinate(-0.6, 0.0, 0.0)]
    assert breadth_collapse(widening) < -0.5


def test_signed_collapse_is_bounded_by_construction_not_by_a_clamp():
    # 1 - later/earlier is unbounded below; (earlier - later)/(earlier + later)
    # is not, which is what lets the combinator's (1 + c) term stay well defined.
    extreme_widening = [PADCoordinate(0.001, 0, 0), PADCoordinate(-0.001, 0, 0),
                        PADCoordinate(1.0, 0, 0), PADCoordinate(-1.0, 0, 0)]
    value = breadth_collapse(extreme_widening)
    assert -1.0 <= value <= 1.0
    assert value < -0.9


# ── The detector over the log ───────────────────────────────────────────────

def test_7ds_watches_both_sides_of_the_wall_at_once():
    # D-7DS (2026-10-19). It used to read one side (a view position), and the main side alone
    # left Micro-AI #3's idle drift invisible. Now one reading sees both.
    still_main = [NEUTRAL] * 10
    drifting_self = [PADCoordinate(step * 0.08, 0.0, 0.0) for step in range(10)]
    state = layer1_only().assess(log_of(still_main, drifting_self, tag=StateTag.IDLE_MONOLOGUE))
    channels = {c.name: c for c in state.channels}
    assert channels["main"].samples == 1                      # standing still adds no points
    assert channels["thought"].persistence_beyond_wandering == pytest.approx(1.0)
    assert state.bias_strength == pytest.approx(1.0)


def swing_log(final_step, steps=10):
    """A calm wander, then one step of `final_step` along pleasure — a swing."""
    path = [PADCoordinate(0.02 * (1 if i % 2 else -1), 0.0, 0.0) for i in range(steps)]
    path.append(PADCoordinate(path[-1].pleasure + final_step, 0.0, 0.0))
    return log_of(path)


def test_a_swing_past_the_measured_ceiling_is_caught():
    guard = SevenDS(layer1_ceilings={}, intensity_ceilings={}, swing_ceilings={"main/active": 0.2}, reinforcement_ceilings={})
    assert guard.assess(swing_log(0.5)).ceiling_exceeded
    assert not guard.assess(swing_log(0.1)).ceiling_exceeded


def test_the_swing_ceiling_actually_reaches_bias_strength():
    guard = SevenDS(layer1_ceilings={}, intensity_ceilings={}, swing_ceilings={"main/active": 0.2}, reinforcement_ceilings={})
    quiet = guard.assess(swing_log(0.1))
    pressed = guard.assess(swing_log(0.8))
    assert pressed.bias_strength > quiet.bias_strength


def test_swing_pressure_is_continuous_not_a_switch():
    guard = SevenDS(layer1_ceilings={}, intensity_ceilings={}, swing_ceilings={"main/active": 0.2}, reinforcement_ceilings={})
    pressures = [guard.assess(swing_log(size)).ceiling_pressure for size in (0.25, 0.3, 0.4, 0.6, 1.0, 1.6)]
    assert pressures == sorted(pressures)
    assert len(set(pressures)) == len(pressures)
    assert pressures[-1] < 1.0


def test_the_ceiling_can_only_scale_bias_up_never_down():
    drifting = log_of([PADCoordinate(step * 0.05, 0.0, 0.0) for step in range(12)]
                      + [PADCoordinate(0.55 + 0.6, 0.0, 0.0)])
    without = layer1_only().assess(drifting).bias_strength
    with_pressure = SevenDS(layer1_ceilings=layer1_only()._layer1_ceilings, intensity_ceilings={}, swing_ceilings={"main/active": 0.1}, reinforcement_ceilings={}).assess(
        drifting).bias_strength
    assert with_pressure >= without
    assert with_pressure <= 1.0


def test_bias_strength_is_continuous_and_bounded():
    drifting = log_of([PADCoordinate(step * 0.05, 0.0, 0.0) for step in range(12)])
    calm = log_of([NEUTRAL, PADCoordinate(0.1, 0, 0)] * 6)

    strong = layer1_only().assess(drifting).bias_strength
    weak = layer1_only().assess(calm).bias_strength
    assert 0.0 <= weak < strong <= 1.0


# ── Counterbalancing retrieval ──────────────────────────────────────────────

def substrate_with_mixed_items():
    substrate = Substrate()
    substrate.write("aligned external", PADCoordinate(0.8, 0.0, 0.0), 0.1,
                    Origin.LEAD, 0.3, self_reference=0.22, reaction=PADCoordinate(-0.26, -0.41, 0.52))
    substrate.write("opposed external", PADCoordinate(-0.8, 0.0, 0.0), 0.1,
                    Origin.LEAD, 0.3, self_reference=0.18, reaction=PADCoordinate(0.31, -0.22, 0.14))
    substrate.write("opposed internal", PADCoordinate(-0.8, 0.0, 0.0), 0.95,
                    Origin.EAL_MONOLOGUE, None, self_reference=0.77, reaction=None)
    return substrate


def test_retrieval_biases_against_the_drift_and_toward_external_material():
    substrate = substrate_with_mixed_items()
    log = log_of([PADCoordinate(step * 0.09, 0.0, 0.0) for step in range(12)])
    guard = layer1_only()
    state = guard.assess(log)

    scored = dict(
        (item.content, score)
        for item, score in guard.retrieval_bias(state, substrate.items)
    )
    # Opposite the drift beats aligned with it...
    assert scored["opposed external"] > scored["aligned external"]
    # ...and externally-originated beats material the drifting loop authored.
    assert scored["opposed external"] > scored["opposed internal"]


def test_retrieval_never_filters():
    substrate = substrate_with_mixed_items()
    log = log_of([PADCoordinate(step * 0.09, 0.0, 0.0) for step in range(12)])
    guard = layer1_only()
    scored = guard.retrieval_bias(guard.assess(log), substrate.items)

    assert len(scored) == len(substrate.items)          # nothing excluded
    assert all(score > 0.0 for _, score in scored)      # nothing zeroed out


def test_no_drift_means_no_preference():
    # The bias arrives continuously; until there is drift to counterbalance,
    # every item scores the same.
    substrate = substrate_with_mixed_items()
    log = log_of([NEUTRAL] * 8)
    guard = layer1_only()
    scores = [s for _, s in guard.retrieval_bias(guard.assess(log), substrate.items)]
    assert scores == pytest.approx([scores[0]] * len(scores))


def test_regulation_has_no_convergence_check_and_should_not():
    # §18.41. `regulation_converged` reported *resolution* at the maximum of the
    # pathology 7DS exists to detect: an instance at persistence 1.0000,
    # collapse 0.8177, bias_strength 1.0000 with a decaying delta read
    # converged at ratio 0.11, because a raw state delta is orthogonal to
    # drift — persistence is displacement over path length, and a rut is a
    # low-delta state. Removed rather than repaired; regulation is a decaying
    # bias, not a converging process (§13).
    assert not hasattr(SevenDS, "regulation_converged")

    # What replaces it: the bias itself, which falls as its cause falls.
    quiet = layer1_only().assess(log_of([NEUTRAL] * 12))
    drifting = layer1_only().assess(
        log_of([PADCoordinate(step * 0.09, 0.0, 0.0) for step in range(12)])
    )
    assert drifting.bias_strength > quiet.bias_strength


# ── §18: can counterbalancing recover a saturated accumulator? ──────────────

def test_counterbalancing_can_recover_a_saturated_accumulator():
    # §18's recovery item, tested here rather than asserted. Removing the
    # per-turn tanh correctly removed a spurious restoring force, which leaves
    # 7DS as the intended one — but 7DS only biases retrieval, and the
    # accumulator can run far past the readout bound. This asks whether
    # opposing material actually pulls it back.
    consolidation = EmotionalConsolidation(initial=0.2, floor=0.02,
                                           evidence_scale=1e9)
    extreme = PADCoordinate(1.0, 0.0, 0.0)
    for _ in range(400):
        consolidation.consolidate([(5.0, extreme)])
    saturated = consolidation.coordinate
    assert saturated.pleasure > 0.9          # readout pinned near the bound

    # 7DS surfaces opposing, externally-originated material; the AI's reasoning
    # credits it, and consolidation pulls back.
    opposing = PADCoordinate(-1.0, 0.0, 0.0)
    for _ in range(400):
        consolidation.consolidate([(5.0, opposing)])

    assert consolidation.coordinate.pleasure < saturated.pleasure
    assert consolidation.coordinate.pleasure < 0.0    # recovered past neutral


def test_recovery_is_slower_than_the_excursion_that_caused_it():
    # The asymmetry worth knowing about: plasticity decays over an instance's
    # life, so a late correction moves less than the early drift it undoes.
    def steps_to_cross(consolidation, target, limit=5000):
        for step in range(limit):
            consolidation.consolidate([(5.0, target)])
            if consolidation.coordinate.pleasure * target.pleasure > 0.5:
                return step
        return limit

    consolidation = EmotionalConsolidation()
    out = steps_to_cross(consolidation, PADCoordinate(1.0, 0.0, 0.0))
    back = steps_to_cross(consolidation, PADCoordinate(-1.0, 0.0, 0.0))
    assert back >= out


def test_a_consistent_push_hidden_in_a_wide_wobble_is_caught_as_one_emotion_reinforced():
    # A steady push along pleasure under a large arousal zigzag: §13 wanted this caught ("an AND
    # would be weakest exactly where sustained hostile input is strongest — consistent direction,
    # wide spread"). Since D-7DS its 3D persistence is read against wandering, and the wobble
    # makes it look like wandering (0.09 against wandering's 0.28 for 13 steps) — so Layer 1 is
    # rightly silent. What catches it is Layer 2's single-emotion trigger: pleasure rises on
    # every step, which no ordinary run in the measurement did.
    straight_and_wide = log_of(
        [PADCoordinate(step * 0.07, 0.4 if step % 2 else -0.4, 0.0) for step in range(14)]
    )
    assert layer1_only().assess(straight_and_wide).bias_strength == pytest.approx(0.0)
    guard = SevenDS(layer1_ceilings={}, intensity_ceilings={}, swing_ceilings={}, reinforcement_ceilings={"main/active": 0.5})
    state = guard.assess(straight_and_wide)
    main = {c.name: c for c in state.channels}["main"]
    assert main.reinforcement == pytest.approx(1.0) and main.reinforced_axis == "pleasure+"
    assert state.bias_strength == pytest.approx(1.0)
    assert state.drift.direction.pleasure > 0.9          # the response pulls against pleasure


def test_bias_strength_stays_continuous_across_a_signal_crossing():
    # max has a kink in its derivative where the two signals cross. Verified to
    # be a kink and not a jump — and nothing triggers on the derivative.
    guard = layer1_only()

    def sweep(t):
        path = []
        for step in range(16):
            along = t * step * 0.06
            wobble = (1.0 - t) * 0.35 * (1.0 - step / 15.0) * (1 if step % 2 else -1)
            path.append(PADCoordinate(along, wobble, 0.0))
        return guard.assess(log_of(path)).bias_strength

    strengths = [sweep(t) for t in np.linspace(0.0, 1.0, 201)]
    jumps = np.abs(np.diff(strengths))
    assert jumps.max() < 0.05                 # continuous in value
    assert all(0.0 <= value <= 1.0 for value in strengths)


def test_both_signals_are_reported_separately():
    # Only the maximum drives the bias, but §18.13 calibrates against the
    # independent distributions, so neither may be collapsed before logging.
    log = log_of([PADCoordinate(step * 0.05, 0.0, 0.0) for step in range(12)])
    state = layer1_only().assess(log)
    assert state.drift.persistence >= 0.0
    assert state.collapse >= 0.0
    assert state.drift.breadth >= 0.0
    assert state.drift.path_length > 0.0


def test_strongly_opposed_items_separate_instead_of_flattening():
    # §18.34 snap point 1, regression. A clamp collapsed every item projecting
    # past 1.0 onto the same opposition, so with a diagonal drift the three most
    # strongly opposed candidates were indistinguishable — inside the mechanism
    # whose only job is ranking by opposition.
    drifting = log_of([
        PADCoordinate(step * 0.08, step * 0.08, step * 0.08) for step in range(10)
    ])
    guard = layer1_only()
    state = guard.assess(drifting)
    assert state.drift.persistence > 0.9          # a genuinely diagonal drift

    substrate = Substrate()
    for value in (0.6, 0.9, 1.0):
        substrate.write(
            f"opposed at {value}", PADCoordinate(-value, -value, -value),
            0.0, Origin.LEAD, 0.2, self_reference=0.15, reaction=PADCoordinate(-0.47, 0.36, -0.08),
        )
    items = list(substrate.items)
    scores = [score for _, score in guard.retrieval_bias(state, items)]
    assert len(set(scores)) == 3                  # they separate at all
    assert scores == sorted(scores)               # and in the right order


def test_the_reported_diagnostics_are_asserted_not_merely_present():
    # The consumer check in CLAUDE.md: a reported field is legitimate only if something reads
    # it. ceiling_pressure reaches bias_strength through each channel's strength; collapse and
    # each channel's reading are the monitoring record §13 asks to be logged separately.
    guard = SevenDS(layer1_ceilings={}, intensity_ceilings={}, swing_ceilings={"main/active": 0.2}, reinforcement_ceilings={})
    quiet = guard.assess(swing_log(0.1))
    assert quiet.ceiling_pressure == pytest.approx(0.0)
    assert quiet.ceiling_exceeded is False
    pressed = guard.assess(swing_log(0.8))
    assert 0.0 < pressed.ceiling_pressure < 1.0
    assert pressed.ceiling_exceeded is True
    assert -1.0 <= pressed.collapse <= 1.0
    main = {c.name: c for c in pressed.channels}["main"]
    assert main.swing_ceiling == 0.2 and main.swing_mode == "active"


# ── The combinator, once collapse can be negative (§18.36) ──────────────────

def test_bias_strength_is_continuous_across_the_sign_change():
    # The join at c = 0 is where a signed metric could introduce a jump. It
    # reduces to exactly max(p, 0) = p there, from both directions.
    for persistence in (0.0, 0.3, 0.7, 1.0):
        assert combine_drift_signals(persistence, 0.0) == pytest.approx(persistence)

        approaching = [
            combine_drift_signals(persistence, c)
            for c in (-0.02, -0.01, -0.001, 0.0, 0.001, 0.01, 0.02)
        ]
        steps = [abs(b - a) for a, b in zip(approaching, approaching[1:])]
        assert max(steps) < 0.05          # no jump anywhere across the join


def test_bias_strength_stays_bounded_and_monotone_in_collapse():
    for persistence in (0.0, 0.5, 1.0):
        values = [
            combine_drift_signals(persistence, c / 20.0) for c in range(-20, 21)
        ]
        assert all(0.0 <= v <= 1.0 for v in values)   # bounded, with no clamp
        assert values == sorted(values)               # monotone in collapse


def test_full_widening_attenuates_to_nothing():
    assert combine_drift_signals(1.0, -1.0) == pytest.approx(0.0)


def test_strong_narrowing_alone_still_triggers_at_full_strength():
    # The rumination signature is the case §13 exists for, and it must still
    # fire on its own — an instance narrowing into a rut without moving far.
    assert combine_drift_signals(0.0, 0.95) == pytest.approx(0.95)
    assert combine_drift_signals(0.05, 0.9) == pytest.approx(0.9)


def test_directional_but_broadening_is_treated_as_exploration():
    # The accepted trade-off, asserted rather than left implicit: strong
    # persistence with strong widening attenuates hard. §18.36 records that a
    # genuinely pathological drift which happens to broaden is attenuated too.
    exploring = combine_drift_signals(0.9, -0.8)
    ruminating = combine_drift_signals(0.9, 0.8)
    assert exploring < 0.2
    assert ruminating > 0.85


# ── §18.22, end to end ──────────────────────────────────────────────────────

class _RenderRecorder(StubReasoner):
    """Records what a thought is actually given — which, since the revision, is exactly
    what the model reads: the reasoner renders every turn it is handed."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rendered: list[tuple[str, ...]] = []

    def think(self, memory, coordinate):
        self.rendered.append(tuple(turn.text for turn in memory))
        return super().think(memory, coordinate)


def test_counterbalancing_surfaces_end_to_end(monkeypatch):
    """The clause §18.22 assumed and never exercised.

    `test_counterbalancing_can_recover_a_saturated_accumulator` injects opposing
    material straight into `consolidate`, so it measures consolidation given
    counterweight — not that 7DS delivers one. That first clause was false in
    production for the whole of layers 5 and 6: `reflect` renders the tail of
    what it is handed, `idle_tick` sorted descending, and the six items reaching
    the prompt were the six *lowest*-biased.

    This runs the real path: real turns, real drift assessed from the real log,
    real retrieval bias, and an assertion on what the prompt receives.

    The pull is switched ON here: it tests the mechanism behind the switch, which production
    keeps OFF (S5, 2026-10-20).
    """
    monkeypatch.setattr(config, "SEVENDS_PULL", True)
    reasoner = _RenderRecorder(settling=0.6)
    orchestrator = Orchestrator(reasoner=reasoner, rng=np.random.default_rng(5))
    orchestrator.run_genesis(max_iterations=12)
    for index in range(16):
        orchestrator.take_turn(
            f"remark {chr(97 + index)} about assorted separate matters", 0.3)
    for _ in range(40):
        if orchestrator.escalate_silence():
            break
    assert orchestrator.state is State.IDLE

    # **The drift is constructed, and that is a change from the first version
    # of this test.** It previously relied on the stub producing drift by
    # itself, which it did — but measured after §18.40 fixed the stub's
    # colliding text, no stub configuration reaches a bias strength above 0.20
    # (persistence 0.06-0.29, collapse swinging either side of zero across
    # settling rates 0.6 to 1.0 and 8 to 16 turns). That is the system behaving
    # correctly rather than a fixture problem: ordinary varied conversation is
    # not drift, and the detector declining to fire on it is the result §13
    # wants. It does mean the condition under test has to be supplied.
    #
    # §13's detector reads the log's coordinate trajectory and nothing else, so
    # appending one is exactly how a drifting instance presents to it. Every
    # other link stays real — the substrate is what the run actually built, the
    # bias is computed from it, and the assertion is on what `idle_tick`
    # renders into the prompt.
    for step in range(config.DRIFT_WINDOW + 8):   # enough to fill §13's window
        orchestrator.log.record(
            delta(0.4),
            StateTag.IDLE_MONOLOGUE,
            main_emotion=PADCoordinate(-0.02 * step, 0.0, 0.0),
            self_referential_emotion=PADCoordinate(-0.02 * step, 0.0, 0.0),
        )

    # A 7DS reading raw Layer 1, so the test does not depend on which healthy maxima config
    # holds: this asserts the PATH — drift in, counterweight reaching the prompt.
    orchestrator._guard = layer1_only()
    guard = orchestrator._guard
    state = guard.assess(orchestrator.log)
    # What a step does after it is logged (D-7DS): 7DS reads the whole substrate again, and
    # that reading biases the next thought.
    orchestrator.last_regulation = state
    assert state.bias_strength > 0.5, "no drift means nothing to counterbalance"

    before = len(reasoner.rendered)
    orchestrator.idle_tick()
    rendered = set(reasoner.rendered[before])
    assert rendered

    scored = guard.retrieval_bias(state, orchestrator.substrate.items)
    shown = [(item, score) for item, score in scored if item.content in rendered]
    held = [(item, score) for item, score in scored if item.content not in rendered]
    assert held, "the fixture must withhold something for this to mean anything"

    # What reaches the prompt is the counterweight, not its opposite.
    assert min(s for _, s in shown) >= max(s for _, s in held)

    # And it is a counterweight in the two senses §13 defines, not just by score:
    # externally-originated material the drifting loop did not author...
    assert (np.mean([i.self_referentiality for i, _ in shown])
            < np.mean([i.self_referentiality for i, _ in held]))
    # ...sitting against the measured drift direction.
    direction = state.drift.direction.to_array()
    assert (np.mean([i.pad.to_array() @ direction for i, _ in shown])
            < np.mean([i.pad.to_array() @ direction for i, _ in held]))


# ── §18.54's predictability: kept as a REPORTED diagnostic of the reward cycle ──
# D-7DS (2026-10-19) replaced it as 7DS's reactive ceiling with ceilings measured on the
# current pipeline; the reward cycle still computes it and the monitor (viz) shows it.

SUSTAINED = ["the same reassuring thing said again and again"]


def _driven(texts, turns=60):
    orchestrator = Orchestrator(
        reasoner=StubReasoner(settling=0.6), rng=np.random.default_rng(5)
    )
    orchestrator.run_genesis(max_iterations=12)
    readings = []
    for index in range(turns):
        orchestrator.take_turn(texts[index % len(texts)], 0.3)
        readings.append(orchestrator.last_regulation)
    return orchestrator, readings


def test_7ds_is_read_after_every_turn_through_the_real_path():
    orchestrator, readings = _driven(SUSTAINED, turns=12)
    assert all(reading is not None for reading in readings)
    assert len({id(reading) for reading in readings}) == len(readings)     # a fresh reading each turn


def test_predictability_is_one_until_the_anchor_is_frozen():
    """The mechanism's weakest point, asserted so it is not forgotten.

    A fresh instance has no anchor and therefore no contraction to report — and
    §17 says the ceiling matters most for fresh instances. The mechanism is
    weakest exactly where the need is greatest (§18.54).
    """
    orchestrator = Orchestrator(
        reasoner=StubReasoner(settling=0.6), rng=np.random.default_rng(3)
    )
    orchestrator.run_genesis(max_iterations=12)
    assert orchestrator.cycle.predictability == 1.0

    for index in range(config.PREDICTABILITY_ANCHOR_SETTLEMENTS + 2):
        orchestrator.take_turn(f"remark {index} about separate things", 0.3)
    assert orchestrator.cycle.predictability != 1.0


def test_swing_pressure_is_zero_below_and_continuous_across():
    # §13: exceedance scales bias strength up, it does not switch modes. Swept across.
    ceiling = 0.2
    guard = SevenDS(layer1_ceilings={}, intensity_ceilings={}, swing_ceilings={"main/active": ceiling}, reinforcement_ceilings={})
    below = [guard.assess(swing_log(size)).ceiling_pressure for size in (0.0, 0.05, 0.1, 0.19)]
    assert below == [0.0, 0.0, 0.0, 0.0]
    across = [guard.assess(swing_log(ceiling + step / 500)).ceiling_pressure for step in range(0, 101)]
    assert across[0] == pytest.approx(0.0, abs=1e-9)
    assert across == sorted(across)
    assert max(b - a for a, b in zip(across, across[1:])) < 0.01


def test_the_contraction_anchor_survives_a_restart(tmp_path):
    orchestrator, _ = _driven(SUSTAINED, turns=30)
    before = orchestrator.cycle.predictability
    assert before > 1.0

    restored = SelfRewardCycle.from_state(orchestrator.cycle.state_dict())
    assert restored.predictability == pytest.approx(before)
