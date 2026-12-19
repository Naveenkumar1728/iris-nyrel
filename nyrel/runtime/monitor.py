"""R9: an optional log of her thoughts, for the lead to read.

Her thinking — genesis, silence, idle — stays in her own world: it never enters the voice
pipeline on its own, and she meets the world only through the lead's voice. This log is the one
window onto it, and it is the lead's, not hers: nothing she does reads it back, it reaches no
prompt, and it changes nothing in her. One line per thought: time, kind, text.

Written outside the repository by whoever constructs it (her entry point takes a path). Her
thoughts can recall the lead's own words, which are never committed.
"""

from __future__ import annotations

import datetime
import pathlib


class ThoughtLog:
    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, kind: str, text: str) -> None:
        stamp = datetime.datetime.now().isoformat(timespec="seconds")
        line = " ".join(text.split())        # one thought, one line — for reading, not parsing
        with self.path.open("a", encoding="utf-8") as log:
            log.write(f"{stamp}  {kind:<8} {line}\n")
