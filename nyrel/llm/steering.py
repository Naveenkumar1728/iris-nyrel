"""The emotional coordinate as a control vector, not as a label (§8, §12, §17).

**This is the whole reason the extraction exists.** Without it the applied PAD
coordinate can reach the model only as text in the prompt. Numbers in a prompt
are still continuous, so that is not itself the forbidden thing — but it routes
an emotional state through a token stream the model has to *read and interpret*,
and §18.113 measured what that costs: through the text path the three axes
partly cancel, and dominance is the strongest separator, while through summed
control vectors they add and dominance is the weakest. **Two paths, opposite
orderings of the same three axes.** The vector path steers through activations,
where the coordinate stays a vector from end to end.

**Nothing here discretizes.** There is no threshold, no bucket, no branch on a
coordinate value. `strength` is continuous in the coordinate, zero exactly at
the origin and nowhere else, and the only conditional is the one that
distinguishes "there is a vector to apply" from "there is not".

**The map, and why it has the shape it has.**

    V(c) = p·V_p + a·V_a + d·V_d, rescaled per layer to norm s(‖c‖)
    s(m)  = S_MAX · m / M_MAX

`M_MAX` is the norm of the maximal coordinate — `PAD_AXIS_MAX · √3`, the corner
of the readout cube — so it is derived from the coordinate's own structural
bound rather than chosen.

**The rescale bounds the NORM, not each axis.** Three axes bounded separately
still combine to √3 at a corner, and §18.64 established that the buffer norm is
the quantity governing coherence. Rescaling also removes an alignment artifact:
the raw sum's norm depends on how aligned the three directions happen to be
(§18.118 measures `arousal∣dominance` at +0.219), so without it the applied
strength would vary with a property of the extraction rather than with the
emotional state.

**Per-layer rescale, because that is how the ceiling was measured.** Every
corruption-onset measurement applied `direction × strength` to a per-layer
unit-norm direction, so "strength" in those measurements *is* the per-layer
norm. Rescaling per layer reproduces exactly the condition under which the
ceiling was located; rescaling the whole buffer at once would not.

**A saturating `m/(m + m_half)` was specified for this map and is deliberately
NOT used — see `config.CVEC_S_MAX` for the full reasoning.** In short: the input
is already bounded, so the free parameter that form introduces would be an
underived constant buying nothing.
"""

from __future__ import annotations

import pathlib

import numpy as np

from nyrel import config
from nyrel.emotion.pad import PADCoordinate

AXIS_FILES = {
    "pleasure": "pad_pleasure_full.npy",
    "arousal": "pad_arousal_full.npy",
    # **The voice-controlled direction.** `pad_dominance_*` from the superseded
    # set is not in the repository and must never be reintroduced: §18.65 and
    # §18.67 record it as detecting grammatical voice rather than agency.
    "dominance": "pad_dominance_full.npy",
}


class ControlVectors:
    """The three PAD directions, and the coordinate-to-buffer map.

    Loaded from `artifacts/vectors/`, which holds committed measurement output —
    read-only, and nothing here writes anywhere. The arrays are model
    parameters, not memory: no coordinate, text or array from this class reaches
    the substrate, and this module imports nothing from `nyrel.substrate`.
    """

    def __init__(
        self,
        directory: pathlib.Path | str | None = None,
        n_layer: int | None = None,
        n_embd: int | None = None,
    ) -> None:
        self.directory = pathlib.Path(directory or config.LLAMACPP_CVEC_DIR)
        self.directions: dict[str, np.ndarray] = {}
        for axis, filename in AXIS_FILES.items():
            path = self.directory / filename
            if not path.exists():
                raise FileNotFoundError(
                    f"no {axis} control vector at {path}. The vectors are "
                    f"committed under artifacts/vectors/; a missing one means the "
                    f"path is wrong, not that steering should be skipped."
                )
            array = np.ascontiguousarray(np.load(path), dtype=np.float32)
            if array.ndim != 2:
                raise ValueError(f"{path} is {array.ndim}-dimensional, expected 2")
            self.directions[axis] = array

        shapes = {axis: a.shape for axis, a in self.directions.items()}
        if len(set(shapes.values())) != 1:
            raise ValueError(f"axis buffers disagree on shape: {shapes}")
        self.rows, self.n_embd = next(iter(shapes.values()))

        # **Checked against the loaded model, because a mismatch here is a
        # ctypes buffer-size error rather than a wrong answer.** The buffer is
        # handed to C as a pointer and a length; a shape that disagrees with the
        # model reads or writes past the end of what the model expects.
        if n_embd is not None and self.n_embd != n_embd:
            raise ValueError(
                f"control vectors are {self.n_embd} wide, model reports "
                f"n_embd={n_embd} — refusing rather than passing a "
                f"wrongly-sized buffer across the ctypes boundary"
            )
        if n_layer is not None and self.rows != n_layer - 1:
            raise ValueError(
                f"control vectors have {self.rows} rows, model reports "
                f"n_layer={n_layer} and the API takes n_embd × (n_layer - 1) "
                f"starting from layer 1 — refusing rather than passing a "
                f"wrongly-sized buffer across the ctypes boundary"
            )

    # ── The map ─────────────────────────────────────────────────────────────

    @staticmethod
    def strength(coordinate: PADCoordinate) -> float:
        """`S_MAX · ‖c‖ / M_MAX`. Continuous, zero only at the origin."""
        return config.CVEC_S_MAX * magnitude(coordinate) / config.CVEC_M_MAX

    def buffer(self, coordinate: PADCoordinate) -> np.ndarray | None:
        """The buffer for `coordinate`, or None when there is nothing to apply.

        None means the origin exactly, where the vector to add is the zero
        vector — returning it as an array of zeros would be equivalent, but None
        lets the caller clear instead, which is the cheaper and more explicit
        path and is what `data=NULL` is for.
        """
        values = (coordinate.pleasure, coordinate.arousal, coordinate.dominance)
        # Validated, never coerced (§17). A coordinate outside the readout cube
        # reaching here means something upstream produced one, and clamping it
        # would destroy the evidence while leaving the strength cap looking
        # honoured.
        outside = [v for v in values
                   if not -config.PAD_AXIS_MAX <= v <= config.PAD_AXIS_MAX]
        if outside:
            raise ValueError(
                f"coordinate outside the readout cube: {values} — refused rather "
                f"than clamped, because the strength cap is derived from the "
                f"cube's corner and a coordinate outside it is not bounded by it"
            )

        magnitude_ = magnitude(coordinate)
        if magnitude_ == 0.0:
            return None

        raw = np.zeros((self.rows, self.n_embd), dtype=np.float32)
        for axis, value in zip(AXIS_FILES, values):
            if value:
                raw += self.directions[axis] * np.float32(value)

        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        if not np.all(norms > 0.0):
            # Three near-orthogonal directions cannot cancel to zero at a
            # non-zero coordinate, so this is a corrupted vector file rather
            # than an arithmetic edge case.
            raise ValueError(
                f"a layer of the summed control vector has zero norm at "
                f"{values} — the direction files are not what they should be"
            )
        scaled = raw * (np.float32(self.strength(coordinate)) / norms)
        return np.ascontiguousarray(scaled, dtype=np.float32)

    def buffer_norm(self, coordinate: PADCoordinate) -> float:
        """The per-layer norm actually applied. Equals `strength` by construction."""
        buffer = self.buffer(coordinate)
        if buffer is None:
            return 0.0
        return float(np.median(np.linalg.norm(buffer, axis=1)))


def magnitude(coordinate: PADCoordinate) -> float:
    """‖c‖ over the three axes. The quantity the cap bounds."""
    return float(np.sqrt(coordinate.pleasure ** 2 + coordinate.arousal ** 2
                         + coordinate.dominance ** 2))
