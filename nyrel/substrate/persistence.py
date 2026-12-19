"""Substrate serialisation.

JSON, deliberately: the store is small at prototype scale, and a
human-inspectable file makes it possible to see what the AI has actually
accumulated — which matters for a project whose central claim is that
personality is earned rather than authored. A binary format would make that
claim unauditable.

Loading a path that does not exist returns an empty substrate rather than
raising. A fresh instance genuinely has nothing, and that is the normal
first-boot case, not an error.

**Stored content vectors belong to the encoder that produced them.** No
encoder's output can be converted into another's: hashing is not invertible, and
an embedding is a learned map with no inverse either. Loading a store under a
different encoder would mix two incompatible representations in
`content_signature` and nothing downstream would notice (§18.72), so the
encoder's identity is written into the store and checked on load. Under §18.74
that check spans model revisions too, since the specific model is part of the
instance's identity. `reencode` migrates a store by re-deriving every vector
from its own stored source text, which is lossless because the text is stored.
"""

from __future__ import annotations

import json
from pathlib import Path

from nyrel import config
from nyrel.emotion.pad import PADCoordinate
from nyrel.substrate.items import MemoryItem, Origin
from nyrel.substrate.store import Substrate

FORMAT_VERSION = 6
"""6 since B3 (2026-10-02): the store carries `newness`, the running total of how new each
write was, which is part of the state the QC delta measures. A version-5 store has no such
total and is refused rather than loaded with one of 0.0: that would read as "nothing she
wrote was new".

5 since the revision (2026-09-30): items carry `self_reference` (D3) beside the weight and
her read `reaction` (Q1, D1; null when not read), `amplitude` may be null (R8), and `origin` gained "lead" and lost "p_cortex" (R1, R4). A
version-4 store is refused rather than read as though its weights meant what they mean now —
before R8 a weight included hand-set origin priors."""


class EncoderMismatch(ValueError):
    """A store's content vectors were produced by a different encoder.

    Its own class rather than a bare `ValueError` so a caller can offer to
    migrate rather than having to match on message text.
    """


def _pad_to_json(coordinate: PADCoordinate) -> list[float]:
    return [coordinate.pleasure, coordinate.arousal, coordinate.dominance]


def to_dict(substrate: Substrate, encoder_identity: str) -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "content_encoder": encoder_identity,
        "main_emotion": _pad_to_json(substrate.main_emotion),
        "self_referential_emotion": _pad_to_json(substrate.self_referential_emotion),
        "newness": substrate.newness,
        "items": [
            {
                "content": item.content,
                "pad": _pad_to_json(item.pad),
                "self_referentiality": item.self_referentiality,
                "self_reference": item.self_reference,
                "reaction": None if item.reaction is None else _pad_to_json(item.reaction),
                "origin": item.origin.value,
                "amplitude": item.amplitude,
                "content_vector": [[i, v] for i, v in item.content_vector],
                "sequence": item.sequence,
                "timestamp": item.timestamp,
            }
            for item in substrate.items
        ],
    }


def from_dict(payload: dict, encoder_identity: str) -> Substrate:
    version = payload.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(
            f"unsupported substrate format version {version!r}, expected {FORMAT_VERSION}"
        )

    stored = payload.get("content_encoder")
    if stored != encoder_identity:
        raise EncoderMismatch(
            f"substrate content vectors were written by {stored!r}, but the "
            f"current content encoder is {encoder_identity!r}. No encoder's "
            f"output converts into another's, so re-derive them from the stored "
            f"text with `persistence.reencode` before loading."
        )

    substrate = Substrate(
        main_emotion=PADCoordinate.from_array(payload["main_emotion"]),
        self_referential_emotion=PADCoordinate.from_array(
            payload["self_referential_emotion"]
        ),
        newness=payload["newness"],
    )
    for record in payload["items"]:
        substrate.append_existing(
            MemoryItem(
                content=record["content"],
                pad=PADCoordinate.from_array(record["pad"]),
                self_referentiality=record["self_referentiality"],
                self_reference=record["self_reference"],
                reaction=(None if record["reaction"] is None
                          else PADCoordinate.from_array(record["reaction"])),
                origin=Origin(record["origin"]),
                amplitude=record["amplitude"],
                content_vector=tuple(
                    (int(i), float(v)) for i, v in record["content_vector"]
                ),
                sequence=record["sequence"],
                timestamp=record["timestamp"],
            )
        )
    return substrate


def _write(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write via a temporary file and replace, so an interrupted save cannot
    # truncate an existing store — §6's "nothing written is discarded" applies
    # to the persisted copy too.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary.replace(path)


def save(
    substrate: Substrate,
    path: Path = config.SUBSTRATE_PATH,
    *,
    encoder_identity: str,
) -> None:
    _write(to_dict(substrate, encoder_identity), path)


def load(
    path: Path = config.SUBSTRATE_PATH, *, encoder_identity: str
) -> Substrate:
    if not path.exists():
        return Substrate()
    return from_dict(json.loads(path.read_text(encoding="utf-8")), encoder_identity)


def reencode(path: Path, encoder) -> int:
    """Re-derive every stored content vector from its own source text.

    Migration is **re-derivation, not conversion**: no encoder's vector can be
    transformed into the vector another would have produced, so the only honest
    migration recomputes from the text. Nothing is lost, because
    §6 stores the source text on every item alongside its vector.

    Operates on the raw payload rather than through `load`, since `load` is the
    thing that refuses a mismatched store. Rewrites in place and returns the
    number of items re-encoded.

    `encoder` is an `ESVCEncoder` — it supplies both `sparse_content` and the
    `content_identity` that will be stamped on the migrated store.

    Takes either a memory-only file (`save`) or her whole-state file (L5,
    `Orchestrator.save`), whose memory sits under `"substrate"`; in the second
    case only the memory's vectors and its encoder stamp change, and everything
    else she has earned is written back untouched.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    store = payload["substrate"] if "substrate" in payload and "items" not in payload else payload
    version = store.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(
            f"unsupported substrate format version {version!r}, expected {FORMAT_VERSION}"
        )
    for record in store["items"]:
        record["content_vector"] = [
            [index, value] for index, value in encoder.sparse_content(record["content"])
        ]
    store["content_encoder"] = encoder.content_identity
    _write(payload, path)
    return len(store["items"])
