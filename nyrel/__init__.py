"""Nyrel AI — model-free core.

Nothing under this package may import an LLM client, an audio library, or
anything else that requires a model download -- with two named exceptions, each
holding its heavy dependency behind a lazy import inside a constructor so that
importing the package costs nothing: `llm/` (the only package permitted to call a
language model) and `voice/` (the only package permitted to run the TTS engine).
This docstring previously stated the rule without the exceptions while `llm/`
already existed, which read as a violation to anyone checking the code against it. That split is from CLAUDE.md and
§4/§12 of the architecture doc: pattern-matching, clustering, cosine/Euclidean
similarity, reward computation and QC delta are plain numpy/scikit-learn, and
only her reasoner (replies and thoughts), the reader of her reactions and the meaning
encoder need a model — all behind the backend seam (R1 removed the P-Cortex summariser). Keeping the boundary at the package level makes a violation an obvious
import rather than a silent drift.

Layer order (build order, each depending only on those before it):
    emotion/     PAD coordinate space
    substrate/   the one entangled memory/personality store (§7)
    qc/          QC Loop delta, logging, relative convergence (§10)
    eal/         Emotion Applied Logic clustering and pattern match (§8)
    reward/      prediction-error self-reward, one turn late (§11)
    safety/      7DS ceiling checks and counterbalancing retrieval bias (§13)
"""
