"""The voice output layer (§14): validated reply text and its generation trace in, audio out.

**Sits beside `nyrel.llm`, under the same rule.** Like `nyrel.llm`, this package is
permitted a heavy native dependency -- the TTS engine -- and imports it lazily,
inside a constructor, so that importing `nyrel.voice` costs nothing and the stub
tier runs without the engine installed. `timing` and `delivery` are pure numpy and
are always importable; only `kokoro` touches the engine.

**What arrives here has already been validated.** Reply text reaches the voice
layer after seam validation (ruling: synthesise after validation, never before), so
nothing unvalidated is ever spoken and the coordinate JSON never reaches the
synthesiser. This layer validates its own inputs the same way: a coordinate outside
the readout cube, a trace that does not match its text, or a word the engine cannot
pronounce is REFUSED, never clamped and never silently skipped.

**Nothing here writes, and nothing here authors.** No substrate import, no DATA_DIR,
no string of our own in any spoken position. The instance's name never enters this
layer: what is spoken is the model's own reply, and nothing more.
"""
