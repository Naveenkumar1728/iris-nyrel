"""Q1's reading: her reaction to a text, read from her own activations with NO vector applied.

Model code, behind the backend seam (Q4, D4): nothing outside `nyrel/llm` imports this, and
`llama_cpp` is imported only when a reader is constructed.

**What is read.** The text alone — bare, no chat template, no control vector — is evaluated on
a second, separate context of the same model, and the residual stream at one layer per axis is
pooled over the text's tokens and projected on that axis's PAD direction (the FULL direction,
the one steering uses). Bare text and the pooling are exactly the conditions the directions
were extracted and the reading was calibrated under; reading her in-conversation activations
instead would be free, and was not done because it is a different condition nobody measured.

**The scale is derived, not chosen** (`artifacts/vectors/reading_calibration.json`, written by
`artifacts/revision_2026_09/s3_reader_calibration.py`): per axis, the midpoint between the two
poles' mean projections reads 0 and the poles read -1 and +1. A sentence more extreme than the
pole examples reads past them; nothing here bounds it — `decide` bounds the emotion once.

**A second context, deliberately.** Evaluating the text on her main context would throw away
the conversation it has cached, and re-reading a conversation costs minutes on this machine.
The weights are one file mapped by both contexts, so the model is not held twice.

**Cost.** One forward pass over the text: measured 118 ms per token (951 ms for an 8-token
sentence). For the lead's sentence that is about a second before she starts to reply. For a
thought it is one more pass over the thought, and nothing waits on a thought.

**Refusals.** A text too short for the pooling, or longer than the reader's context, has no
reading: `read` returns None and the caller counts it. Nothing is truncated to fit.

The capture mechanism (llama.cpp's `cb_eval` callback) and its three silent-failure traps are
documented in `artifacts/cb_eval_tap.py`, which the PAD directions were extracted with; the
code below is that mechanism, narrowed to the layers the reading needs.
"""

from __future__ import annotations

import ctypes
import json
import os
import struct
from pathlib import Path

import numpy as np

from nyrel import config

AXES = ("pleasure", "arousal", "dominance")

_CALLBACK_REFS: list = []
"""**Never let these be garbage collected.** The C side holds the callback's pointer for the
context's lifetime; if Python collects it the process crashes rather than raising."""


class _Tap:
    """Captures the named `l_out-*` tensors of one evaluation, and nothing else."""

    def __init__(self, ggml, wanted: set[bytes]) -> None:
        self._ggml = ggml
        self._wanted = wanted
        self.captured: dict[str, list[np.ndarray]] = {}
        self.error: Exception | None = None
        self.armed = False
        self._shape_offset: int | None = None

    def _shape(self, tensor: int, nelements: int) -> tuple[int, ...]:
        """Find `ne[]` inside the opaque struct by product-check (self-validating)."""
        raw = ctypes.string_at(tensor, 320)
        candidates = [self._shape_offset] if self._shape_offset is not None else []
        candidates += [o for o in range(0, 320 - 32, 8) if o != self._shape_offset]
        for offset in candidates:
            ne = struct.unpack_from("<4q", raw, offset)
            if all(0 < n < 10_000_000 for n in ne) and ne[0] * ne[1] * ne[2] * ne[3] == nelements:
                self._shape_offset = offset
                return ne
        raise RuntimeError(
            f"could not resolve the shape of a tensor with {nelements} elements — the struct "
            f"layout has changed and reading it would produce a plausible wrong shape")

    def __call__(self, tensor: int, ask: bool, user_data: int) -> bool:
        if not self.armed:
            return False
        name = self._ggml.ggml_get_name(tensor) or b""
        if ask:
            # Phase one: answer only for what is wanted, or the whole graph is delivered.
            return name in self._wanted
        # An exception raised inside a ctypes callback is printed and DISCARDED, not
        # propagated, so nothing here may rely on raising: a failure is kept on the tap and
        # `ReactionReader.read` raises it once the evaluation has returned.
        try:
            nelements = self._ggml.ggml_nelements(tensor)
            nbytes = self._ggml.ggml_nbytes(tensor)
            if self._ggml.ggml_element_size(tensor) != 4 or nbytes != nelements * 4:
                raise RuntimeError(f"{name!r} is not contiguous float32; refusing to read it as such")
            ne = self._shape(tensor, nelements)
            buffer = (ctypes.c_float * nelements)()
            self._ggml.ggml_backend_tensor_get(tensor, buffer, 0, nbytes)
            # ne is (n_embd, n_tokens, 1, 1) in ggml's fastest-first order. A text longer than
            # the library's batch (512 tokens) is evaluated in several batches and each
            # delivers its own rows, in order — so rows are APPENDED per name. The first
            # version kept only one delivery; measured against the model, a 1074-token
            # thought came back with 512 rows.
            self.captured.setdefault(name.decode("utf-8", "replace"), []).append(
                np.ctypeslib.as_array(buffer).reshape(ne[1], ne[0]).copy())
        except Exception as error:                       # noqa: BLE001 — see the comment above
            self.error = error
        return True


def _ggml_library():
    """ggml's own helpers, every signature declared (an undeclared restype truncates pointers)."""
    import llama_cpp

    lib_dir = os.path.join(os.path.dirname(llama_cpp.__file__), "lib")
    os.add_dll_directory(lib_dir)                       # must precede CDLL, or it is "not found"
    ggml = ctypes.CDLL(os.path.join(lib_dir, "ggml-base.dll"))
    ggml.ggml_get_name.argtypes = [ctypes.c_void_p]
    ggml.ggml_get_name.restype = ctypes.c_char_p
    ggml.ggml_nelements.argtypes = [ctypes.c_void_p]
    ggml.ggml_nelements.restype = ctypes.c_int64
    ggml.ggml_nbytes.argtypes = [ctypes.c_void_p]
    ggml.ggml_nbytes.restype = ctypes.c_size_t
    ggml.ggml_element_size.argtypes = [ctypes.c_void_p]
    ggml.ggml_element_size.restype = ctypes.c_size_t
    ggml.ggml_backend_tensor_get.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    ggml.ggml_backend_tensor_get.restype = None
    return ggml


POOLINGS = {
    "rest": (2, lambda rows: rows[1:].mean(axis=0)),
    "last": (1, lambda rows: rows[-1]),
    "all": (1, lambda rows: rows.mean(axis=0)),
}
"""Pooling name -> (fewest tokens it needs, the pooling). Which one is used is not chosen here:
it is whatever the calibration was measured with, named in the calibration file."""


class ReactionReader:
    """Reads her reaction to a text. One instance holds one small context of the model."""

    def __init__(
        self,
        model_path: str | None = None,
        calibration_path: Path | None = None,
        vectors_dir: Path | None = None,
        n_ctx: int | None = None,
    ) -> None:
        import llama_cpp
        import llama_cpp._internals as internals
        from llama_cpp import Llama

        directory = vectors_dir or config.LLAMACPP_CVEC_DIR
        calibration = json.loads(
            (calibration_path or directory / "reading_calibration.json").read_text(encoding="utf-8"))
        if calibration["pooling"] not in POOLINGS:
            raise ValueError(f"unknown pooling {calibration['pooling']!r} in the reading calibration")
        self._minimum, self._pool = POOLINGS[calibration["pooling"]]
        self._axes = []
        for axis in AXES:
            entry = calibration["axes"][axis]
            direction = np.load(directory / entry["direction"]).astype(np.float64)[entry["layer"]]
            if not entry["half_gap"] > 0.0:
                raise ValueError(f"{axis}: the calibration's half-gap must be positive")
            self._axes.append((f"l_out-{entry['layer']}", direction,
                               float(entry["midpoint"]), float(entry["half_gap"])))

        ggml = _ggml_library()
        self._tap = _Tap(ggml, {name.encode() for name, _, _, _ in self._axes})
        callback = llama_cpp.llama_cpp.ggml_backend_sched_eval_callback(self._tap)
        _CALLBACK_REFS.extend((callback, self._tap))

        # The callback has to be in the context's parameters before the context exists, and
        # `Llama.__init__` fills them just before constructing it: patched for this one
        # construction and restored, which needs no fork of llama-cpp-python.
        original = internals.LlamaContext.__init__

        def patched(context, *, model, params, verbose=True):
            params.cb_eval = callback
            params.cb_eval_user_data = None
            return original(context, model=model, params=params, verbose=verbose)

        internals.LlamaContext.__init__ = patched
        try:
            self._llama = Llama(
                model_path=model_path or config.LLAMACPP_MODEL_PATH,
                n_ctx=n_ctx or config.LLAMACPP_N_CTX, verbose=False)
        finally:
            internals.LlamaContext.__init__ = original
        self.unreadable = 0
        """Texts that had no reading (too short for the pooling, or longer than the context)."""

    def read(self, text: str) -> tuple[float, float, float] | None:
        """(pleasure, arousal, dominance) in pole units, or None when the text cannot be read."""
        tokens = self._llama.tokenize(text.encode("utf-8"), add_bos=False, special=False)
        if not self._minimum <= len(tokens) < self._llama.n_ctx():
            self.unreadable += 1
            return None
        self._llama.reset()
        self._tap.captured = {}
        self._tap.error = None
        self._tap.armed = True
        try:
            self._llama.eval(tokens)
        finally:
            self._tap.armed = False
        if self._tap.error is not None:
            raise RuntimeError("the activation capture failed") from self._tap.error
        reading = []
        for name, direction, midpoint, half_gap in self._axes:
            rows = np.concatenate(self._tap.captured.get(name) or [np.zeros((0, len(direction)))])
            if rows.shape[0] != len(tokens):
                raise RuntimeError(f"{name} has {rows.shape[0]} rows for {len(tokens)} tokens")
            projection = float(self._pool(rows.astype(np.float64)) @ direction)
            reading.append((projection - midpoint) / half_gap)
        return tuple(reading)
