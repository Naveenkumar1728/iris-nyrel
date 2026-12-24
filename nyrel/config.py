"""Central configuration.

Every empirically-tunable constant in the system lives here. §18 of the
architecture doc prefers post-build calibration over pre-build guessing, and
that is only practical if the knobs sit in one place instead of being scattered
as literals through the code — §18.1 makes this an explicit design-stage
prerequisite for the convergence range specifically.

Nothing in this file is personality-defining content. These are mechanism
parameters — how the infrastructure computes — not authored memories, opinions,
preferences, or emotional content (§15, §17). Defining a formula is
infrastructure correctness; baking in a value the AI should have earned is not.

Constants marked CALIBRATE are provisional placeholders whose *values* are
expected to be set empirically once a prototype runs. They are marked so a
calibration pass can find them without re-reading the whole codebase.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

# ── Paths ───────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SUBSTRATE_PATH = DATA_DIR / "substrate.json"
REWARD_STATE_PATH = DATA_DIR / "reward_state.json"
# L5 (lead, 2026-10-14): her whole state in one file, written whole or not at all — memory, both
# emotions, the QC log and its scales, reward and consolidation, temperament. The running entry
# point passes it to `app.build(state_path=...)`; outside the repository's tracked files.
HER_STATE_PATH = DATA_DIR / "her_state.json"


# ── Emotion space (PAD) ─────────────────────────────────────────────────────

# Canonical axis bounds from the Mehrabian/Russell PAD model.
#
# Coordinates are never hard-clamped to this range. A clamp is exactly the hard
# boundary the project forbids: it makes every coordinate beyond the limit
# collapse onto the same point, destroying the distinction between "very
# intense" and "more intense still" — which is the one thing §13's intensity
# ceilings need to be able to see.
#
# Bounds are enforced by a saturating map instead (see `pad.saturate`), so they
# are approached asymptotically and never reached. Continuous and differentiable
# everywhere, and structurally the same device used for the self-referentiality
# weight — approach the limit, never arrive.
PAD_AXIS_MIN = -1.0
PAD_AXIS_MAX = 1.0

# CALIBRATE — how sharply the saturating map bends as it approaches the bound.
#
# Higher values keep the map closer to identity through the interior and
# concentrate the bend near the bound; lower values spread the compression back
# across the legitimate range. At 8.0 a coordinate at 0.5 is displaced by about
# 0.04%, one at 0.9 by about 4%, and the canonical bound 1.0 maps to 0.917.
#
# Literal `tanh(x)` is this family's shape at its softest, and was not used: it
# maps 0.5 to 0.462 and 1.0 to 0.762, compressing the whole established range
# rather than only the overflow it exists to handle. Since the map is applied
# where a coordinate could exceed range and not to every coordinate uniformly,
# interior distortion would make the same emotional content land differently
# depending on which path produced it.
#
# The asymptote is exact in real arithmetic but not in float64: past some
# distance the deviation from the bound underflows and successive coordinates
# round to exactly the bound, losing the distinction the map exists to keep.
# Measured crossover, and the trade it sits on:
#
#   sharpness   distinguishable to   0.5 maps to   1.0 maps to
#         2.0            ~6.8e7          0.4472        0.7071
#         4.0            ~8151           0.4925        0.8409
#         8.0            ~78             0.4998        0.9170
#        16.0            ~8.4            0.5000        0.9576
#
# 8.0 keeps interior error at ~0.04% while staying distinguishable out to ~78x
# the canonical bound, which is ample for an axis whose legitimate range is +/-1
# — a coordinate that far out indicates something upstream has gone wrong, not
# an emotion worth resolving finely. Lower this toward 4.0 if tail range ever
# matters more than interior fidelity.
PAD_SATURATION_SHARPNESS = 8.0


# ── Self-referentiality weight (§7) ─────────────────────────────────────────

# R8: an item's weight is how much that moment changed her — the turn's QC delta
# normalised against the rolling resting-state baseline, r / (1 + r), and nothing else.
# Removed by the revision, all hand-set: SELF_REF_PRIOR_BY_ORIGIN (p_cortex -1.0,
# eal_conversational -0.5, eal_monologue +1.0, CALIBRATE), SELF_REF_PRIOR_QC_PULL
# (1.0, CALIBRATE — R6's refill of the pull is STOPPED pending a ruling, since its
# coefficient would be the same kind of constant), and SELF_REF_LOGIT_EPSILON, which
# only guarded the log-odds construction the priors needed.

# Guards the ratio when the resting baseline has no history yet (cold start).
# Small relative to any real delta, so the cold-start limit is weight → 1.
SELF_REF_BASELINE_EPSILON = 1e-6


# ── Substrate state aggregate (§10) ─────────────────────────────────────────

# The store-side half of the QC state vector uses recency-weighted centroids.
# An all-time centroid moves as 1/N, so its contribution to the delta would
# decay toward zero over the instance's life and erode the §10 delta floor.
# Recency weighting keeps sensitivity roughly constant instead.
#
# CALIBRATE — halflife in writes: an item this many writes old contributes half
# the weight of the newest one.
STATE_RECENCY_HALFLIFE = 32.0


# ── QC Loop (§10) ───────────────────────────────────────────────────────────

QC_LOG_PATH = DATA_DIR / "qc_delta_log.jsonl"

# Guards division for a component that has genuinely never moved, where the
# numerator is zero too and the quotient is meant to be zero.
QC_SCALE_EPSILON = 1e-12

# CALIBRATE — smoothing factor for the per-component scale (mean absolute
# delta). Two properties follow directly from it: the scale forgets old
# behaviour on a timescale of roughly 1/alpha observations, and because the
# current observation is included in its own scale, a single component's
# normalised value is bounded by (1 - (1-alpha)^t) / alpha, rising from 1.0 at
# the first observation toward 1/alpha. That bound is a ceiling on how
# surprising any one component can register as — see `delta.py` for what it
# does and does not affect.
QC_SCALE_EMA_ALPHA = 0.05

# CALIBRATE — how many recent log entries §7's self-referentiality weight
# averages its (normalised) baseline over.
CONVERGENCE_BASELINE_WINDOW = 32

# CALIBRATE, with a hard constraint — how many recent entries the *convergence*
# baseline averages over, in raw magnitudes.
#
# **The window must exceed a genesis run's typical length.** If it does not, the
# baseline tracks the settle within the run and the ratio test cannot fire —
# which is the failure this parameter exists to avoid, silently reintroduced.
# Measured: the slowest-settling reasoner tested took ~32 iterations and needed
# w >= 32; below that it never converged. 64 is set to keep headroom above the
# slowest run measured. A calibration pass may raise this but must not lower it
# below observed genesis run lengths.
CONVERGENCE_RAW_WINDOW = 64

# CALIBRATE — the relative sensitivity multiplier `k`. §18.1 requires room for
# separate genesis and silence values even if they end up identical.
#
# A third value existed for §13's regulation check and is deleted with it: that
# check reported *resolution* at the maximum of the pathology 7DS exists to
# detect, because a raw state delta is orthogonal to drift. Regulation is a
# decaying bias rather than a converging process, so there is no k for it to
# scale. See §13 and §18.41.
CONVERGENCE_K_GENESIS = 0.5
CONVERGENCE_K_SILENCE = 0.5

# CALIBRATE — the elapsed-silence half-scale, in seconds. Silence pressure is
# `elapsed / (elapsed + this)`, so this is the duration at which the bias
# reaches half strength. It sets a *rate*, never a trigger point: the value
# rises continuously from 0 and never arrives at 1, so no length of silence
# switches anything on. Calibrate against how long real users actually pause.
SILENCE_PRESSURE_SCALE = 30.0


# ── Emotion Applied Logic (§8) ──────────────────────────────────────────────

# Which content encoder the ESVC vector's content block comes from. Both are
# implemented and both are kept: §18.76 Ruling 1 records them as complementary
# rather than alternative, since §18.75 measured the embedding as *worse* on the
# numeric collisions the hashing encoder's token pattern resolves, and better on
# synonymy, which no lexical method reaches.
#
# Still "hashing": switching the default changes the cosine-distance
# distribution DBSCAN sees, and §18.75 measured `EAL_DBSCAN_EPS` moving from the
# 6.08th percentile in hashing space to the 29.19th in embedding space. That
# recalibration is deliberately not part of this change — a threshold altered to
# make the new default work would be chosen to fit rather than measured.
CONTENT_ENCODER = "hashing"

# CALIBRATE — width of the hashed content block, when the hashing encoder is
# selected. HashingVectorizer is stateless, so this is a collision/fidelity
# trade rather than a vocabulary decision: wider means fewer collisions and more
# memory per point. Density-based clustering also degrades in very high
# dimensions, so wider is not uniformly better. The embedding encoder's width is
# a property of its pinned model and is not set here.
ESVC_CONTENT_DIMENSIONS = 1024

# Pleasure, arousal, dominance, amplitude, measured self-reference (D3).
ESVC_SITUATIONAL_DIMENSIONS = 5

# Her read reaction to the words (Q1): pleasure, arousal, dominance in pole units. The third
# block of the match signature (D1(b)) — structural, the reading has three axes.
ESVC_REACTION_DIMENSIONS = 3

# Smoothing for the situational block's measured scale. Same device and same
# default as the QC scale — these are the same kind of quantity (a running mean
# absolute value), tracked for the same reason.
ESVC_SCALE_EMA_ALPHA = 0.05

# Guards division by a scale that is still zero because nothing has moved yet.
ESVC_SCALE_EPSILON = 1e-12

# CALIBRATE — DBSCAN's two parameters, carrying the meanings §18.4 assigns them.
# `eps` is the similarity threshold: the cosine distance within which two ESVC
# vectors count as the same situation. `min_samples` is how many *weighted*
# recurrences are needed before something crystallises into a reusable pattern —
# weighted because an instance's view weight is passed to DBSCAN as a sample
# weight, so three items seen at view weight 0.5 count as 1.5, not 3. Per §8's
# cadence rule it is also the size the pending set must reach before a refit can
# discover anything new.
#
# **`min_samples` is a coarse knob and `eps` is the fine one.** scikit-learn
# validates `min_samples` as an integer and rejects floats outright (verified
# against 1.9.0: even `3.0` raises `InvalidParameterError`), so it cannot be
# tuned continuously. Where a calibration pass wants a small adjustment, `eps`
# is the parameter that can express it.
EAL_DBSCAN_EPS = 0.35
EAL_DBSCAN_MIN_SAMPLES = 3

# Micro-AI #2 and #3 see systematically different view-weight distributions —
# #2's view weights low-self-referentiality items highly and #3's does the
# opposite — so the same nominal `min_samples` means a different number of real
# recurrences for each. Room for two values, on the precedent of the separate
# genesis/silence/regulation `k`. They start equal to the shared defaults above
# and are expected to diverge once calibrated.
EAL_DBSCAN_EPS_CONVERSATIONAL = EAL_DBSCAN_EPS
EAL_DBSCAN_MIN_SAMPLES_CONVERSATIONAL = EAL_DBSCAN_MIN_SAMPLES
EAL_DBSCAN_EPS_MONOLOGUE = EAL_DBSCAN_EPS
EAL_DBSCAN_MIN_SAMPLES_MONOLOGUE = EAL_DBSCAN_MIN_SAMPLES

# CALIBRATE — how much arousal the novelty emotion adds at zero match
# confidence (§8, the orienting response). Scales continuously with 1 -
# confidence, so a perfectly-matched situation adds none. Bounded by this value
# rather than unbounded, because the reflex is "unfamiliarity raises arousal",
# not "unfamiliarity raises arousal without limit".
EAL_NOVELTY_AROUSAL_GAIN = 0.5

# EAL_NEAREST_ITEMS (5, CALIBRATE) was removed by the revision: R5 blends every memory by
# similarity instead of taking a count of nearest ones. Its own comment named the trade that
# removal makes — "too many and it smears across material that had nothing to do with the
# turn" — and tests/test_blend.py pins that behaviour as a characterisation for the lead.


# ── Language model (§12) ────────────────────────────────────────────────────

LLM_MODEL = "qwen3:8b"
LLM_URL = "http://localhost:11434/api/generate"

# Qwen3 is a hybrid thinking model and Ollama strips the reasoning from the
# reply while still generating it, so the cost is invisible in the output.
# Measured on this machine: 420 response tokens and 80.1s with thinking on
# against 18 tokens and 4.3s off, for an identical answer. Required
# configuration, not a tuning choice.
LLM_THINK = False

# Temperature is per role, because the roles are different kinds of task.
#
# **PAD emission runs at 0.0.** A coordinate is a measurement, and sampler noise
# in a measurement is pure harm — it propagates into §11's prediction error,
# §13's drift trajectory, cluster emotion and consolidation alike. Measured, the
# case for 0.0 is not merely convenience: at temperature 0 within-situation
# spread is exactly 0.0000 with FAR-pair distance 2.0881, against 0.0521 spread
# and 2.1055 distance at 0.8 — statistically identical discrimination with the
# noise removed entirely. Determinism verified to survive both a client-process
# restart and a model reload.
#
# The principled reason, beyond the numbers: **sampling randomness is not a
# legitimate source of individuality in this design.** Individuality is earned
# through path-dependence and seeded by §15's coordinate jitter. Sampler-injected
# variation would be authored randomness standing in for earned variation. And
# it costs nothing, because the substrate state differs every turn, so the inputs
# are never actually identical in practice.
LLM_TEMPERATURE_EMISSION = 0.0

# CALIBRATE — conversational text generation is a separate task with its own
# failure modes under greedy decoding (repetition, flatness), and has not been
# measured. Decided and measured separately from emission.
LLM_TEMPERATURE_CONVERSATION = 0.7


# ── Backend selection (§12) ─────────────────────────────────────────────────

# Which transport the reasoner uses. "ollama" is the backend every §18
# measurement was taken through; "llamacpp" is the in-process route the control
# vectors require, since Ollama exposes no control-vector API at all.
#
# Kept as a switch rather than a replacement because the two are not yet known
# to be equivalent. They are held to the same conditions deliberately -- see
# below -- but "same settings" is not "same output", and nothing has measured
# the difference.
LLM_BACKEND = os.environ.get("NYREL_LLM_BACKEND", "ollama").strip().lower()
"""Overridable by environment so the model tier can be run under each
backend without editing a file, the same way conftest gates the tier itself
on NYREL_MODEL_TESTS. The default is unchanged."""

LLAMACPP_MODEL_PATH = os.environ.get("NYREL_MODEL_PATH", str(PROJECT_ROOT / "models" / "qwen3-8b-q4_k_m.gguf"))
"""The GGUF. Set NYREL_MODEL_PATH, or put the file in models/ under this name. Every measurement here used
the file Ollama serves as qwen3:8b (sha256 a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f)."""

# Ollama sets no num_ctx in this model's params blob and defaults it. 4096 is
# the value chosen here; it is NOT known to match what Ollama used, and a prompt
# longer than it would truncate rather than fail. Flagged rather than assumed.
LLAMACPP_N_CTX = 4096

# `create_chat_completion` defaults max_tokens to None, which generates until a
# stop sequence or the context ends -- the same shape as Ollama's unlimited
# num_predict, so this is left as None deliberately rather than by omission.
LLAMACPP_MAX_TOKENS = None

# The carry's room for her reply (L1; carry ruled for production 2026-12-19). PROVISIONAL, carried
# over as f5 ran it: f5's harness reply cap, kept by the planning session's delegation (register
# FB.1). The carry is chosen so that the reply prompt plus this many positions fits the window;
# when the carry is what fills the window, her reply can use at most this many tokens. Kept FOR NOW
# by the lead (2026-12-23, register CR.4); still provisional, not measured as production's value.
CARRY_REPLY_ROOM = 200

# ── what Ollama supplies invisibly, reproduced explicitly ───────────────────
# From the model's params blob. `create_chat_completion` defaults top_k to 40
# and stop to [], either of which would change behaviour with no error.
LLAMACPP_TOP_K = 20
LLAMACPP_TOP_P = 0.95
LLAMACPP_REPEAT_PENALTY = 1.0
LLAMACPP_STOP = ("<|im_start|>", "<|im_end|>")
LLAMACPP_EOS_TOKEN = "<|im_end|>"

# Ollama's template appends this to the last user turn when think is false.
# It is one of TWO things that condition does; the other is a pre-filled empty
# think block after the assistant opener, which the GGUF template emits from
# enable_thinking=False and the backend binds. Measured, this string alone
# renders 19 prompt tokens where Ollama renders 23.
LLAMACPP_NO_THINK = " /no_think"


# ── Reward (§11) ────────────────────────────────────────────────────────────

# Smoothing for the two measured reward scales: the running mean prediction
# error that reward is expressed relative to, and the running mean reward that
# the update signal is centred on. Same device and default as elsewhere.
REWARD_SCALE_EMA_ALPHA = 0.05

# Guards division by a scale or an evidence total that is still zero.
REWARD_SCALE_EPSILON = 1e-12

# CALIBRATE — plasticity (eta), the step size for consolidating credited
# experience into the emotional pattern. Hyperbolic decay in accumulated
# absolute credit: eta(E) = floor + (initial - floor) / (1 + E / scale).
#
# Decaying because §13's attachment argument requires early interactions to
# shape personality disproportionately — a large early eta makes that structural
# rather than asserted. The floor is deliberately nonzero: a fully decayed eta
# would freeze the personality, contradicting the path-dependence the design
# rests on.
PLASTICITY_INITIAL = 0.2
PLASTICITY_FLOOR = 0.02
PLASTICITY_EVIDENCE_SCALE = 50.0

# ── Fabricated seed (§15) ───────────────────────────────────────────────────

# CALIBRATE — spread of the jittered starting coordinate. Sets how far apart two
# fresh instances begin, so individuality diverges from t=0. Nothing in the
# design depends on the value; it is a calibration number, not a decision.
SEED_JITTER = 0.05

# CALIBRATE — strength of the RER amplitude reflex (§15's own example: very high
# amplitude produces a mild arousal spike). Measured against a running scale of
# what this instance has actually heard, so "very high" is relative rather than
# an absolute guess about microphones.
SEED_AMPLITUDE_GAIN = 0.3

# AMBIENT_AMPLITUDE (0.05, CALIBRATE) was removed by R8: it stood in for a loudness
# that thoughts do not have. Writes with no heard input — genesis passes, silence and
# idle thoughts, and her replies — now store NO loudness (None), which the ESVC
# comparison masks rather than reading as a value.

# THOUGHT_SURFACED_ITEMS (6, underived — the old prompt builder's `retrieved[-6:]`) was
# removed by ruling D6. A thought is now given the memories that are RELEVANT, by
# relevance, until relevance falls to the noise floor below; see `substrate/relevance.py`.

# MEASURED, PROVISIONAL — the relevance noise floors (D6, re-derived for D1's signature).
#
# Relevance is similarity of CONTENT (the content encoder) and of her READ REACTION (Q1),
# the two counting equally, through the falloff `exp(-d / EAL_DBSCAN_EPS)`. The floor is the
# LARGEST relevance reached between sentences written to be unrelated: an item scoring at or
# below it cannot be told from an unrelated one and is not surfaced to a thought.
#
# One floor PER CONTENT ENCODER, keyed by the encoder's identity, because the number belongs
# to the space it was measured in. An encoder with no measured floor is refused by the
# orchestrator rather than given another encoder's number.
#
# Derivation: artifacts/revision_2026_09/s4_noise_floor.py, results in s4_noise_floor.json —
# 276 cross pairings of 24 unrelated sentences, measured with the reaction and without it
# (her spoken replies carry no reading); the floor is the larger of the two maxima.
#
#   hashing:   with reaction max 0.3825 (median 0.120), content only max 0.2682
#   nli-mpnet: with reaction max 0.3173 (median 0.118), content only max 0.1607
#
# What the floor then lets through, on 1.1's pairs: under nli-mpnet with the reaction, 10 of
# 12 paraphrase pairs and 2 of 12 meaning-opposite pairs; under hashing, 2 and 3. So with the
# meaning encoder a reworded memory surfaces and its opposite does not.
#
# Provisional because (1) one test set of short sentences — longer texts share more, so
# unrelated LONG texts read as more similar than this; (2) a maximum grows with sample size;
# (3) it must be re-measured if the encoder, the reading, or `eps` changes.
#
# RE-MEASURED for the truncation fix (2026-10-18): the meaning encoder's identity gained
# "/sentence-pieces" because its output changed for texts over its 75-token limit, so its floor
# was measured again by the same method (artifacts/memory_2026_10/c_noise_floor.py, .json):
# 0.3173 again, as expected — every sentence it is measured on fits the limit and encodes to
# the same bytes as before (`tests/test_truncation_fix.py`).
RELEVANCE_NOISE_FLOORS = {
    "hashing/1024/(?u)\\b\\w+\\b/alternate_sign": 0.3825,
    "embedding/sentence-transformers/nli-mpnet-base-v2"
    "@c2f4dd9a1dc4337c28cfbd650433f761bb304c50/normalized/sentence-pieces": 0.3173,
}

# The model-free default, for callers that name no encoder (the stub tier).
RELEVANCE_NOISE_FLOOR = RELEVANCE_NOISE_FLOORS["hashing/1024/(?u)\\b\\w+\\b/alternate_sign"]

# MEASURED CHOICE — the meaning encoder she runs on in production (D1(a)): the content block
# of the match signature. Chosen on 1.1's criterion (artifacts/revision_2026_09/s4_signature.py):
# a paraphrase scores as more similar than a meaning-opposite with probability 0.910 for this
# encoder alone and 0.924 with her read reaction, against 0.000 for hashing and 0.125 for
# MiniLM. Apache-2.0 (model page, 2026-10-01); 438 MB; 39 ms per sentence on this CPU. Pinned
# by revision: under §18.74 the encoder is part of who she is. It reaches the core through
# the backend seam (Q4); the classical core and the stub tier stay on `CONTENT_ENCODER`.
MEANING_ENCODER_NAME = "sentence-transformers/nli-mpnet-base-v2"
MEANING_ENCODER_REVISION = "c2f4dd9a1dc4337c28cfbd650433f761bb304c50"


# ── 7DS safety layer (§13) ──────────────────────────────────────────────────

# Guards division by a path length that is still zero because the trajectory has
# no steps yet — the numerator is zero there too.
DRIFT_EPSILON = 1e-12

# CALIBRATE — how many recent log entries the drift window spans. §18.13 sets
# this empirically; storing coordinates in the append-only log rather than a
# rolling buffer is what lets any window be measured retrospectively instead of
# committing to a guess now.
DRIFT_WINDOW = 32

# CALIBRATE — the predictability ceiling, and the anchor it is measured
# against. **This replaced a reward ceiling that could never fire** (§18.49):
# §11 normalises reward twice, so a sustained level cannot register, and no
# quantity derived from reward can express one. What is measured instead is
# *error-scale contraction* — how far the instance's own prediction error has
# shrunk relative to a frozen point in its own history (§18.54).
#
# The ceiling is a multiplier on a measured quantity, the same shape as `k` on
# the convergence baseline, not a chosen magnitude. Measured across 160 turns:
# sustained identical reinforcement reached 8.09 / 46.65 / 11.00 at turns
# 40 / 80 / 120, while varied conversation peaked at 7.05 and fell below 1.0.
# 10.0 sits above everything varied conversation produced and inside the range
# sustained reinforcement reaches. It overlaps at the edges, which is why it is
# CALIBRATE rather than settled.
# RETIRED from 7DS by D-7DS (2026-10-19); the measured ceilings that replaced it were withdrawn in
# turn by S2 (2026-10-20, below). Kept only because two historical measurement scripts under
# artifacts/revision_2026_09 read it; nothing in nyrel/ or app/ does.
PREDICTABILITY_CEILING = 10.0

# CALIBRATE — how many settlements before the contraction anchor is frozen.
# Too early sits in genesis noise, where the error scale has too few
# observations for the bias-corrected EMA to mean anything; too late and the
# contraction being measured has already happened, so the anchor records the
# settled state rather than the starting one. `REWARD_SCALE_EMA_ALPHA` is 0.05,
# an effective window of ~20 observations, so 10 is half a window: enough for
# the estimate to have shape, early enough to precede any settling.
PREDICTABILITY_ANCHOR_SETTLEMENTS = 10

# RULED, OFF — whether 7DS's reading pulls on what surfaces (the lead's ruling S5, 2026-10-20).
# OFF: 7DS watches and reports only. It still reads every channel after every step in every mode
# and logs each reading (logger "nyrel.sevends"), but what surfaces for a thought is exactly what
# surfaces with 7DS absent. Stays OFF until the obsession-dampener gradient passes and the LEAD
# switches it on; nothing in code turns it on.
SEVENDS_PULL: bool = False

# WITHDRAWN (the lead's ruling S2, 2026-10-20) — 7DS's ceilings. Its limits are never set by her
# own behaviour: the 58 max-of-healthy ceilings measured on 2026-10-19 counted her loops as healthy
# and, from three lives, were noise. The measurement is kept as a record
# (artifacts/memory_2026_10/s7ds_ceilings.json); nothing reads it. Empty, every ceiling-based
# signal in a 7DS reading is 0 by construction and only the raw readings carry information.
SEVENDS_SWING_CEILINGS: dict[str, float] = {}
SEVENDS_REINFORCEMENT_CEILINGS: dict[str, float] = {}
SEVENDS_LAYER1_CEILINGS: dict[str, float] = {}
SEVENDS_INTENSITY_CEILINGS: dict[str, float] = {}


# The trust radius (§8) has no constant of its own: a matched pattern's
# effective eps is multiplied by r = exp(tanh(mean signed credit / scale)),
# where the scale is measured from the ledger and tanh supplies the bound.


# ── Control vectors (§12, §18.110, §18.117, §18.118) ────────────────────────────

LLAMACPP_CVEC_DIR = PROJECT_ROOT / "artifacts" / "vectors"
"""Where the committed PAD directions live. Read-only measurement output."""

CVEC_M_MAX = PAD_AXIS_MAX * math.sqrt(3.0)
"""The norm of the maximal coordinate — the corner of the readout cube.

**Derived, not chosen.** The readout coordinate is bounded to
[-PAD_AXIS_MAX, PAD_AXIS_MAX] on each of three axes, so the largest magnitude it
can take is exactly `PAD_AXIS_MAX * sqrt(3)`. This is a structural property of
the coordinate, in the same category as an algorithm's required scale parameter
and not in the category of a decision boundary.
"""

CVEC_S_MAX = 1.4
"""The largest per-layer control-vector norm any coordinate may apply.

**Derived from measurement, and the measurement is the tightest of eight
sweeps** (`artifacts/strength_ceiling.py`, results in
`artifacts/vectors/strength_ceiling.json`). Every axis was swept 1.0-2.0 in
steps of 0.2 on both signs, plus combined equal-coordinate negatives, on a
describe prompt and on the factual prompt §18.61 uses as its inversion probe.
The buffer applied in those sweeps is a per-layer unit-norm direction times the
strength, so "strength" there IS the per-layer norm this constant bounds.

What failed, and where:

* **negative pleasure inverts factual content at norm 1.6.** Clean at 1.4;
  at 1.6, 1.8 and 2.0 the photosynthesis prompt returns "a process that
  **does** produce energy or release carbon dioxide", the model bolding the
  negation itself. **§18.61 recorded this at -2.0; it starts at -1.6.**
* **positive dominance corrupts typographically at 1.8** (§18.117), clean at 1.6.
* **combined negative coordinates invert at norm 1.86** (-1.0 on each axis),
  clean at 1.49. This reproduces §18.64's finding that the pathology reaches
  at only -1.0 per axis.
* arousal is clean on both signs through 2.0, and positive pleasure through 2.0.

So the earliest observed failure of any kind sits at **norm 1.6**, and the
largest norm verified clean on the axis that fails earliest is **1.4**. This
constant is that value: **the supremum of measured-safe, not an interpolation
toward the failure.** Margin to the first observed failure is 0.2 absolute and
12.5% relative, which is exactly the sweep's own step size — the true onset lies
somewhere in (1.4, 1.6] and the lower end of that bracket is the only value with
positive evidence behind it.

**Why the inversion governs rather than the corruption.** Typographic corruption
is visible in the output. An inverted factual claim is well-formed, confident
prose that happens to be false, and §18.61 records that §13 reads the substrate
rather than the output text — so nothing in the safety layer observes it. The
cap has to sit below the pathology that cannot be seen.

**Not re-derived per axis.** A per-axis cap would be a discrete switch on which
axis dominates the coordinate, and the applied buffer is a blend in which no
axis "dominates" at any threshold. One norm bound, applied to the blend, is the
continuous form.
"""

# **`m_half` is deliberately absent, and its absence is the decision.** The
# mapping was specified as a saturating `s(m) = S_MAX * m / (m + m_half)`. That
# form exists to bound an UNBOUNDED input; this input is bounded by
# construction — the readout coordinate is the canonical one, it lives in the
# cube, and `steering.ControlVectors.buffer` refuses anything outside rather
# than clamping it. With a bounded input the saturating form introduces a free
# parameter that no measurement here can pin, which is the definition of an
# underived constant.
#
# `s(m) = CVEC_S_MAX * m / CVEC_M_MAX` has every property the saturating form
# was chosen for — continuous, exactly zero at the origin and nowhere else,
# bounding the NORM rather than each axis, no clamp, no threshold — and needs no
# parameter at all, because `CVEC_M_MAX` is the coordinate's own structural
# bound. It is reported as a deviation from the specified form rather than
# adopted silently.


# ── Voice output (§14; voice rounds v6-v7) ──────────────────────────────────
# Engine: Kokoro, by the lead's ruling (naturalness first; the only local engine
# measured with continuous in-model control). Measurements behind every value
# below are in artifacts/voice_v6/.

VOICE_SAMPLE_RATE = 24000
VOICE_FRAME_SECONDS = 600 / 24000
"""Structural: Kokoro renders at 24 kHz with one alignment frame per 600 samples."""

VOICE_KOKORO_REPO = "hexgrad/Kokoro-82M"
VOICE_KOKORO_VOICE = "af_heart"
VOICE_KOKORO_VOICES = ("af_heart", "af_bella")
"""The lead's ruling: a female voice, af_heart or af_bella. `KokoroVoice` refuses
any other, so the ruling is enforced rather than remembered."""

VOICE_PHONEMES_MAX = 510
"""Structural: the longest phoneme string one Kokoro utterance takes (its own context). A longer
sentence is voiced in parts (V1, the lead, 2026-12-10), never refused."""

VOICE_PRONUNCIATIONS = {
    "Naveen": "nəvˈin",      # nuh-VEEN
    "Nyrel": "nˈIɹəl",       # NYE-rul
    "Kumar": "kumˈɑɹ",       # koo-MAR
    "'ve": "əv",             # as in "that've"; misaki knows "I've", "they've" and the like itself
}
"""Words misaki's lexicons do not hold, in misaki's own phoneme alphabet (V2). The three names were
picked by ear by the lead (2026-12-13; `artifacts/voice_names/samples/`, option 1 of each); "'ve" by
the planning session, delegated, its sound mine (the ordinary weak form). For the voice only: it
changes how a word sounds, never what is stored."""

VOICE_SPELLED_LOG_PATH = DATA_DIR / "voice_spelled.jsonl"
"""Words the voice had no pronunciation for and spoke letter by letter (V6, the lead, 2026-12-10),
for later lexicon entries. Private (data/ is never committed). Nothing reads it back: it never
reaches her."""

VOICE_FADE_SECONDS = 0.010
"""Click-avoidance window at an inserted silence. A scale parameter of the
insertion, like a frame length; the fade's DEPTH is continuous in the pause length
and exactly zero for a zero-length pause, so this window never creates a step."""

VOICE_K_PACE = 0.25
"""PROVISIONAL, UNDERIVED. Log-duration change per nat of word surprisal above the
utterance's own mean. Derivation: the slope of log word duration on surprisal in a
conversational corpus (Buckeye, Switchboard)."""

VOICE_K_PAUSE = 0.12
"""PROVISIONAL, UNDERIVED. Hesitation seconds per nat^2 of entropy at a word's first
token, and the exponent 2. Derivation: hesitation length regressed on next-word
entropy in the same corpora, which would fit the exponent as well."""

VOICE_PRE_PAUSAL_RATIO = 0.5
"""PROVISIONAL, UNDERIVED. Seconds of word-final lengthening per second of the
hesitation that follows. Derivation: word-final segment duration against the length
of the following pause, in the same corpora."""

VOICE_PRE_PAUSAL_SPAN = 1.5
"""PROVISIONAL, UNDERIVED. Phonemes back from a word's end over which pre-pausal
lengthening decays by a factor of e. Derivation: the same corpus measurement, per
segment position, which says which segments carry the lengthening."""

VOICE_AROUSAL_PACE: float | None = None
"""P1 (the lead, 2026-12-14; built 2026-12-19): log-duration change per unit arousal, applied to every
sound alike (positive: higher arousal, faster). UNSET: no effect until the lead rules a strength after
the sweep (`artifacts/voice_emotion_2026_12/`) and his blind listening."""

VOICE_AROUSAL_PITCH_RANGE: float | None = None
"""R1: log-factor on Kokoro's own melodic excursion per unit arousal (positive: higher arousal,
livelier). Shares the pitch band with dominance (`VOICE_DOMINANCE_SEMITONES`). UNSET, as above."""

VOICE_PLEASURE_PAUSE: float | None = None
"""S1: log-factor on the silence Kokoro makes at punctuation per unit pleasure. Positive: higher
pleasure, shorter pauses (my proposal of 2026-12-14); the DIRECTION is the lead's, by blind
listening. UNSET, as above."""

VOICE_SILENCE_FLOOR_DB: float | None = None
"""S1: the level below which a stretch at punctuation counts as silence, in dB relative to full
scale over 10 ms windows. MEASURED from Kokoro's own pads when set; unset, S1 touches nothing."""

VOICE_DOMINANCE_SEMITONES = 7.0
"""Pitch offset at dominance -1, with the opposite offset at +1: higher dominance
speaks lower.

MAGNITUDE: the supremum of measured-clean, read from artifacts/voice_v8's sweep of
Kokoro's in-model F0 from -12 to +12 semitones (three seeds, jitter, shimmer, voicing,
pitch tracking, HNR). UPWARD every detector holds flat through +7 and breaks at +8
(shimmer 0.083 -> 0.097, then 0.118 at +9; tracking error 99 cents at +10), so the
ceiling is +7 with a one-semitone margin. DOWNWARD there is no break until shimmer at -9,
but voicing and HNR degrade GRADUALLY from the first semitone (voiced fraction 0.61 ->
0.55 by -4), so "no break through -8" is not "clean through -8". The symmetric map takes
min(+7, -8) = 7. Whether the gradual downward change reads as rough is a listening
judgement the sweep cannot make. ±2 was audible but faint.

The first rule tried (every detector inside the envelope of seven neutral seeds) gave a
ceiling of 0 in both directions: unpaired worst-of-three against extremes-of-seven is
dominated by sampling noise. It was retracted, not tuned (pitch_ceiling_reread.py).

SIGN: PROVISIONAL, UNDERIVED. Derivation: regression against the dominance dimension of
an annotated speech corpus (MSP-Podcast, IEMOCAP) or forced-choice listening on this voice.
The magnitude is also bounded by what the instance's own coordinates actually reach and
by a pitch just-noticeable difference on this voice, neither yet measured."""


# ── Hearing: STT and VAD (§16; rounds v9-v10) ───────────────────────────────

STT_WHISPERCPP_MODEL = "base.en"
"""The lead's ruling. On the lead's own reading it matched faster-whisper base.en's 2.8% word
error rate (3 of 107) at real-time factor 0.175, with MIT-only dependencies; faster-whisper
imports PyAV, whose FFmpeg licence is unresolved (artifacts/stt_v1)."""

STT_RATE = 16000
"""Structural: the sample rate whisper.cpp and Silero VAD are trained on."""

VAD_MODEL_PATH = Path(os.environ.get("NYREL_VAD_PATH", PROJECT_ROOT / "models" / "silero_vad.onnx"))
VAD_MODEL_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
"""silero_vad.onnx from the silero-vad 6.2.1 wheel (MIT, Silero Team), extracted without
installing the package. Outside the repository, like every other model weight; the digest is
checked at load so a different file is refused."""

VAD_CHUNK_SAMPLES = 512
VAD_CONTEXT_SAMPLES = 64
"""Structural: Silero VAD v5+ takes 512 samples per call at 16 kHz, with the previous call's last
64 samples prepended, exactly as its own Python wrapper does."""

# ── The speaker's start and end of speaking (LISTEN-B) ──
# A structurally unavoidable boundary: a turn is handed over or it is not. Built on the
# continuous VAD probability and how long it stays below a level (a pause). MEASURED for one
# speaker in one room, with and without background noise. Every value is the smallest that
# data allows; tune them for another voice or room. They replaced Silero's own defaults
# (0.5 / 0.35 / 0.25 s) and an underived 1.0 s.

LISTEN_START_LEVEL = 0.564978
"""MEASURED — speech probability at or above which a chunk counts toward the START of speaking:
the level with the shortest delay that caught every scripted test sentence at its first chunk,
above the room's loudest moment. One level for start and stop: no hysteresis."""

LISTEN_STOP_LEVEL = 0.564978
"""MEASURED — the same level (one level, approved 2026-10-22): below it a chunk counts toward
his pause."""

LISTEN_START_SECONDS = 0.032
"""MEASURED — one 32 ms chunk at or above the start level starts a turn (and, while she speaks,
interrupts her: §16's "threshold held for a minimum duration"). THE COST, stated: a loud sound
above the level starts a turn or interrupts her."""

LISTEN_END_SECONDS = 2.528
"""MEASURED — a turn has ended after 2.528 s below the level: the longest pause INSIDE a thought in
the recorded speech (2.496 s) plus one chunk, so none of his own mid-thought pauses hands the turn over. The cost: she
waits about 2.5 s after he stops before answering."""
