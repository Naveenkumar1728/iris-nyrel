"""The refusal type for model output — backend-neutral by construction.

**What was here (the revision, 2026-09-29).** `parse_emission`, which read a PAD coordinate out
of the JSON line every prompt asked for, and refused one outside the stated range. R7 removed
emotion JSON from every prompt: emotion reaches her by control vector only, and her emotional
state is decided by EAL from what was said or thought, never reported by the model. With no
coordinate asked for, there is nothing to parse, so the parser is gone. The lesson it carried
— validate at the seam and refuse, never coerce (§18.24: a prompt without its axis definitions
produced `arousal: 6`) — still governs everything that crosses this seam, now text.

What stays is the refusal type, because text is still validated: `nyrel.llm.turns` refuses a
reply with no text, or one carrying think markup, rather than storing or speaking it. Nothing
here imports a transport, a client library, or `config`.
"""

from __future__ import annotations


class EmissionError(ValueError):
    """The model returned something that is not usable.

    Raised rather than repaired: output the caller cannot trust must not reach her memory or
    her voice wearing the same type as output that can.
    """
