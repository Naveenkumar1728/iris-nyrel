import json

import pytest

from nyrel.eal.encoding import ESVCEncoder, HashingContentEncoder
from nyrel.emotion.pad import NEUTRAL, PADCoordinate
from nyrel.substrate import persistence
from nyrel.substrate.items import Origin
from nyrel.substrate.store import Substrate

IDENTITY = HashingContentEncoder().identity


@pytest.fixture
def populated():
    substrate = Substrate()
    substrate.main_emotion = PADCoordinate(0.1, -0.2, 0.3)
    substrate.self_referential_emotion = PADCoordinate(-0.4, 0.5, 0.6)
    substrate.write("synthetic fixture A", PADCoordinate(0.0, 0.1, 0.2), 0.25,
                    Origin.LEAD, 0.15, self_reference=None, reaction=PADCoordinate(-0.47, 0.36, -0.08))
    # A thought has no loudness (R8): None, which must survive the round trip as absence.
    substrate.write("synthetic fixture B", PADCoordinate(0.3, 0.4, 0.5), 0.75,
                    Origin.EAL_MONOLOGUE, None, self_reference=0.61, reaction=PADCoordinate(0.12, 0.58, -0.33))
    return substrate


def test_absent_loudness_survives_the_round_trip_as_absence(populated, tmp_path):
    path = tmp_path / "substrate.json"
    persistence.save(populated, path, encoder_identity=IDENTITY)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["items"][0]["amplitude"] == 0.15
    assert payload["items"][1]["amplitude"] is None           # null, not 0.0 and not 0.05
    loaded = persistence.load(path, encoder_identity=IDENTITY)
    assert loaded.items[0].amplitude == 0.15
    assert loaded.items[1].amplitude is None


def test_roundtrip_preserves_items_and_both_emotions(populated, tmp_path):
    path = tmp_path / "substrate.json"
    persistence.save(populated, path, encoder_identity=IDENTITY)
    loaded = persistence.load(path, encoder_identity=IDENTITY)

    assert loaded.main_emotion == populated.main_emotion
    assert loaded.self_referential_emotion == populated.self_referential_emotion
    assert loaded.items == populated.items


def test_roundtrip_preserves_the_state_snapshot(populated, tmp_path):
    path = tmp_path / "substrate.json"
    persistence.save(populated, path, encoder_identity=IDENTITY)
    before = populated.snapshot().to_array()
    after = persistence.load(path, encoder_identity=IDENTITY).snapshot().to_array()
    assert before == pytest.approx(after)


def test_loading_a_missing_file_yields_an_empty_substrate(tmp_path):
    # First boot is the normal case, not an error.
    substrate = persistence.load(
        tmp_path / "does-not-exist.json", encoder_identity=IDENTITY
    )
    assert len(substrate) == 0
    assert substrate.main_emotion == NEUTRAL


def test_save_creates_the_data_directory(populated, tmp_path):
    path = tmp_path / "nested" / "substrate.json"
    persistence.save(populated, path, encoder_identity=IDENTITY)
    assert path.exists()


def test_saved_file_is_human_inspectable(populated, tmp_path):
    path = tmp_path / "substrate.json"
    persistence.save(populated, path, encoder_identity=IDENTITY)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["items"][1]["origin"] == "eal_monologue"
    assert payload["items"][1]["self_referentiality"] == 0.75


def test_unknown_format_version_is_rejected(populated, tmp_path):
    payload = persistence.to_dict(populated, IDENTITY)
    payload["format_version"] = 999
    with pytest.raises(ValueError):
        persistence.from_dict(payload, IDENTITY)


def test_save_leaves_no_temporary_file_behind(populated, tmp_path):
    path = tmp_path / "substrate.json"
    persistence.save(populated, path, encoder_identity=IDENTITY)
    assert list(tmp_path.iterdir()) == [path]


# ── Encoder identity guard and migration (§18.72) ────────────────────────────

def test_the_store_records_which_encoder_produced_its_vectors(populated, tmp_path):
    path = tmp_path / "substrate.json"
    persistence.save(populated, path, encoder_identity=IDENTITY)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["content_encoder"] == IDENTITY


def test_a_store_written_by_a_different_encoder_is_refused(populated, tmp_path):
    # The failure §18.72 records: hashed vectors from two configurations mixed
    # in one content_signature, with nothing raising. This is what stops it.
    path = tmp_path / "substrate.json"
    persistence.save(populated, path, encoder_identity="hashing/1024/OLD/alternate_sign")
    with pytest.raises(persistence.EncoderMismatch) as excinfo:
        persistence.load(path, encoder_identity=IDENTITY)
    assert "OLD" in str(excinfo.value)
    assert "reencode" in str(excinfo.value)


def test_reencode_rederives_vectors_from_the_stored_text(populated, tmp_path):
    # Migration is re-derivation, not conversion: the vectors written under the
    # stale identity are wrong, and re-encoding the stored text repairs them.
    path = tmp_path / "substrate.json"
    # Pin the encoder rather than taking the configured default: this test is
    # about reencode, not about which encoder happens to be selected.
    encoder = ESVCEncoder(HashingContentEncoder())
    persistence.save(populated, path, encoder_identity="hashing/1024/OLD/alternate_sign")
    stale = json.loads(path.read_text(encoding="utf-8"))
    stale["items"][0]["content_vector"] = [[3, 1.0]]        # a vector from nowhere
    path.write_text(json.dumps(stale), encoding="utf-8")

    migrated = persistence.reencode(path, encoder)

    assert migrated == 2
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["content_encoder"] == IDENTITY
    expected = [list(pair) for pair in encoder.sparse_content("synthetic fixture A")]
    assert payload["items"][0]["content_vector"] == expected


def test_reencode_makes_a_refused_store_loadable_again(populated, tmp_path):
    path = tmp_path / "substrate.json"
    persistence.save(populated, path, encoder_identity="hashing/1024/OLD/alternate_sign")
    with pytest.raises(persistence.EncoderMismatch):
        persistence.load(path, encoder_identity=IDENTITY)

    persistence.reencode(path, ESVCEncoder(HashingContentEncoder()))

    loaded = persistence.load(path, encoder_identity=IDENTITY)
    assert [item.content for item in loaded.items] == [
        "synthetic fixture A",
        "synthetic fixture B",
    ]


def test_reencode_preserves_everything_except_the_vectors(populated, tmp_path):
    path = tmp_path / "substrate.json"
    persistence.save(populated, path, encoder_identity="hashing/1024/OLD/alternate_sign")
    before = json.loads(path.read_text(encoding="utf-8"))

    persistence.reencode(path, ESVCEncoder(HashingContentEncoder()))
    after = json.loads(path.read_text(encoding="utf-8"))

    for old, new in zip(before["items"], after["items"]):
        for field in ("content", "pad", "self_referentiality", "origin",
                      "amplitude", "sequence", "timestamp"):
            assert old[field] == new[field]
    assert before["main_emotion"] == after["main_emotion"]
