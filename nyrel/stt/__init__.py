"""Hearing (§16 input pipeline): audio in, a validated transcript with per-word confidence out.

**Beside `llm/` and `voice/`, under the same rule.** The engine is imported lazily inside its
constructor, so importing `nyrel.stt` costs nothing and the stub tier runs without it.
`transcript` and `hearing` are pure numpy; only `whispercpp` touches the engine.

**The seam is a protocol, like `nyrel.llm.backend.Backend`.** `Transcriber` is what the system
depends on; whisper.cpp is one implementation and is swappable. A streaming engine -- which
§16 Direction A (the AI interrupting on low comprehension) needs, and which is DEFERRED -- fits
the second protocol, `StreamingTranscriber`, without changing callers: it still satisfies
`Transcriber`, and additionally accepts audio incrementally. Nothing implements it yet.

**Per-word confidence is continuous and WEAK.** Measured on the lead's reading, whisper.cpp
base.en's word confidence averaged 0.92 on correctly recognised words and 0.83 on the three it
got wrong (artifacts/stt_v1). That is a gradient worth carrying, not an error detector: nothing
in the system may treat a low value as proof a word was misheard, and nothing may drop or replace
a word because of it.

**The transcript is the user's speech, unedited.** Nothing here filters, corrects or replaces a
word. By the lead's ruling this includes the instance's own name when the user says it: a
transcript of what was actually said is legitimate input, and removing a word from it would be
an authored intervention. What IS refused -- counted, and never replaced with filler -- is a
transcript that carries no speech at all.
"""
