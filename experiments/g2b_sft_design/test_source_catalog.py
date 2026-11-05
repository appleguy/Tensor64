import json

import pytest

from experiments.g2b_sft_design.source_catalog import build_catalog, iter_catalog_records, load_fixture_manifests
from experiments.g2b_sft_design.test_source_manifest import chat, digest, fixture
from experiments.g2b_sft_design.test_verified_replay import inputs


def pair(tmp_path):
    train = fixture(tmp_path, "TRAIN", chat(), "train")
    dev = fixture(tmp_path, "DEV", chat("DEV", turns=[["user", "another"], ["assistant", "different"]]), "dev")
    return train, dev


def test_catalog_publishes_verified_role_scoped_records(tmp_path):
    train, dev = pair(tmp_path)
    output = tmp_path / "catalog.sqlite"
    receipt = build_catalog(*train, *dev, output)
    assert receipt["train_records"] == receipt["dev_records"] == 1
    assert receipt["admission_verified"] is False and receipt["near_duplicate_reviewed"] is False
    assert [r["record_id"] for r in iter_catalog_records(output, receipt["catalog_sha256"], "TRAIN")] == ["train"]
    assert [r["record_id"] for r in iter_catalog_records(output, receipt["catalog_sha256"], "DEV")] == ["dev"]
    with pytest.raises(ValueError, match="role or catalog hash"):
        list(iter_catalog_records(output, receipt["catalog_sha256"], "EVAL"))
    with pytest.raises(FileExistsError):
        build_catalog(*train, *dev, output)
    assert [r["record_id"] for r in iter_catalog_records(output, receipt["catalog_sha256"], "TRAIN")] == ["train"]


def test_catalog_refuses_hash_mismatch_and_never_publishes(tmp_path):
    train, dev = pair(tmp_path)
    path = tmp_path / "train.jsonl"
    record = chat(turns=[["user", "tampered"], ["assistant", "answer"]])
    path.write_text(json.dumps(record) + "\n")
    output = tmp_path / "catalog.sqlite"
    with pytest.raises(ValueError, match="hash mismatch"):
        build_catalog(*train, *dev, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".g2b-catalog-*"))


@pytest.mark.parametrize("overlap", ["record", "content", "source", "sha"])
def test_catalog_rejects_exact_overlap_without_publishing(tmp_path, overlap):
    train, dev = pair(tmp_path)
    manifest = json.loads(dev[0].read_text())
    if overlap == "record":
        record = chat("DEV", record_id="train", turns=[["user", "another"], ["assistant", "different"]])
    elif overlap == "content":
        record = chat("DEV")
    else:
        record = chat("DEV", turns=[["user", "another"], ["assistant", "different"]])
    data = (json.dumps(record) + "\n").encode()
    (tmp_path / "dev.jsonl").write_bytes(data)
    manifest["sources"][0]["sha256"] = digest(data)
    if overlap == "source":
        manifest["sources"][0]["source_id"] = "train"
    if overlap == "sha":
        # Identical source bytes cannot validly claim different roles. Reusing
        # the TRAIN source therefore fails the role check before publication.
        data = (tmp_path / "train.jsonl").read_bytes()
        (tmp_path / "dev.jsonl").write_bytes(data)
        manifest["sources"][0]["sha256"] = digest(data)
    payload = json.dumps(manifest).encode()
    dev[0].write_bytes(payload)
    output = tmp_path / "catalog.sqlite"
    with pytest.raises(ValueError):
        build_catalog(*train, dev[0], digest(payload), output)
    assert not output.exists()


def test_catalog_rejects_duplicate_ids_and_wrong_role(tmp_path):
    train, dev = pair(tmp_path)
    data = ((json.dumps(chat()) + "\n") * 2).encode()
    (tmp_path / "train.jsonl").write_bytes(data)
    manifest = json.loads(train[0].read_text())
    manifest["sources"][0]["sha256"] = digest(data)
    payload = json.dumps(manifest).encode()
    train[0].write_bytes(payload)
    with pytest.raises(ValueError, match="duplicate record"):
        build_catalog(train[0], digest(payload), *dev, tmp_path / "duplicate.sqlite")
    with pytest.raises(ValueError, match="wrong manifest"):
        build_catalog(*dev, *train, tmp_path / "wrong.sqlite")


def test_fixture_materialization_matches_original_reader_and_requires_synthetic(tmp_path):
    train, dev = inputs(tmp_path, "TRAIN"), inputs(tmp_path, "DEV")
    loaded = load_fixture_manifests(tmp_path / "TRAIN.json", train["manifest_sha256"],
                                    tmp_path / "DEV.json", dev["manifest_sha256"])
    assert loaded == (train, dev)
    manifest = json.loads((tmp_path / "TRAIN.json").read_text())
    manifest["synthetic"] = False
    payload = json.dumps(manifest).encode()
    (tmp_path / "TRAIN.json").write_bytes(payload)
    with pytest.raises(ValueError, match="synthetic"):
        load_fixture_manifests(tmp_path / "TRAIN.json", digest(payload),
                               tmp_path / "DEV.json", dev["manifest_sha256"])
