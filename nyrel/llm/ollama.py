"""The Ollama HTTP transport — kept for the measurement tools, not a way to build her.

**What was here, and why it is gone (the revision, 2026-09-29).** This module held
`OllamaReasoner`: Micro-AI #1's summarisation prompt and the reply and reflection frames
("You are replying in your own voice, in the first person…", "You are thinking to yourself,
unprompted…"), the PAD numbers written into every prompt, and the request for an emotion JSON
on the final line. R1 removed the summariser; R2 forbids any text reaching her but the lead's
words and her own memory; R7 forbids emotion as text and any emotion JSON. None of it could
survive, so none of it remains in `nyrel/`. Her reasoner is `nyrel.llm.turns.TurnReasoner`.
The historical tools that drove the old reasoner (tools/capture_genesis.py,
conversational_coordinate.py, genesis_input_variants.py, long_run.py, scale_sweep.py) are records
of how past measurements were produced and no longer run against this package.

**What stays.** `OllamaBackend`, the HTTP transport, and `_post`, which the tools patch and call
directly. R10: her entry point (`app.build`) cannot select it — it cannot steer, and under R7
emotion reaches her by vector only.
"""

from __future__ import annotations

import json
import urllib.request
import warnings

from nyrel import config
from nyrel.llm.backend import check_head

__all__ = ["OllamaBackend"]


def _post(prompt: str, temperature: float, timeout: float) -> str:
    payload = json.dumps({
        "model": config.LLM_MODEL,
        "think": config.LLM_THINK,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }).encode()
    request = urllib.request.Request(
        config.LLM_URL, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read()).get("response", "")


class OllamaBackend:
    """The Ollama HTTP transport.

    Satisfies `Backend`. Everything this supplies implicitly rather than
    explicitly — the ChatML template, the `/no_think` injection that enforces
    `LLM_THINK=False`, and four sampler defaults from the model's params blob —
    is recorded in `nyrel.llm.backend`, because a replacement has to reproduce
    all six and none of them is visible at a call site.

    Delegates to the module-level `_post` rather than inlining the request, so
    that the tools which patch and call `ollama._post` directly keep working.
    """

    steers = False
    """This backend cannot apply a control vector, and says so rather than
    ignoring one. See `__init__`."""

    traces = False
    """This backend records no per-token confidence: the request asks the server for
    text only. Announced with the steering warning in `__init__`, since both are the
    in-process backend's capabilities this one lacks."""

    last_trace = None

    aborts = False
    """An HTTP request cannot be stopped mid-generation from here: the server keeps computing.
    Announced with the other missing capabilities in `__init__`."""

    def abort(self) -> None:
        raise NotImplementedError(
            "OllamaBackend cannot abort a generation in progress; barge-in needs "
            "NYREL_LLM_BACKEND=llamacpp")

    def clear_abort(self) -> None:
        """Nothing to clear: this backend never holds an abort request."""

    def __init__(self, timeout: float = 300.0, announce: bool = True) -> None:
        self._timeout = timeout
        if announce:
            # **Once, at construction, and loudly.** Steering happens by writing
            # a control vector into the model's own layers, which requires the
            # model in-process; this transport reaches it over HTTP and has no
            # such access. The alternative to saying so here is accepting a
            # coordinate per call and dropping it, which is a behavioural
            # divergence between backends with nothing anywhere to notice —
            # §18.101's failure, whose whole lesson is that the invisible
            # differences are the expensive ones. Warned rather than raised
            # because Ollama stays usable for measurement: it is unsteered, not broken.
            warnings.warn(
                "OllamaBackend cannot apply PAD control vectors: steering "
                "requires the model in-process and this transport is HTTP. Any "
                "coordinate passed to generate() is IGNORED, so this run is "
                "unsteered. It also records no per-token confidence. Her entry "
                "point (app.build) refuses it; use it for measurement only.",
                RuntimeWarning,
                stacklevel=2,
            )

    def generate(
        self,
        prompt: str,
        temperature: float,
        coordinate: object | None = None,
        head: int | None = None,
    ) -> str:
        """`coordinate` is accepted and ignored — announced at construction.

        `head` is honoured, vacuously: the contract is that `prompt[:head]` is
        evaluated with no control vector, and this backend applies none
        anywhere. It is validated all the same, so a malformed head is caught
        here too rather than only on the backend where it would matter.
        """
        check_head(prompt, head)
        return _post(prompt, temperature, self._timeout)
