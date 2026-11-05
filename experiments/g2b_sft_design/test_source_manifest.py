import hashlib
import json

import pytest

from experiments.g2b_sft_design.source_manifest import read_manifest, verify_train_dev_disjoint


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fixture(tmp_path, role, record, name="data"):
    data = (json.dumps(record) + "\n").encode()
    (tmp_path / f"{name}.jsonl").write_bytes(data)
    manifest = {"version": 1, "role": role, "train_source_families": ["family"],
                "sources": [{"source_id": name, "path": f"{name}.jsonl", "sha256": digest(data), "kind": "chat"}]}
    encoded = json.dumps(manifest).encode()
    path = tmp_path / f"{name}.json"
    path.write_bytes(encoded)
    return path, digest(encoded)


def chat(role="TRAIN", **changes):
    return {"record_id": role.lower(), "role": role, "source_family": "family", "accepted_for_training": True,
            "turns": [["user", "question"], ["assistant", "answer"]], **changes}


def test_pinned_sources_and_roles(tmp_path):
    path, sha = fixture(tmp_path, "TRAIN", chat())
    loaded = read_manifest(path, sha, "TRAIN")
    assert loaded["records"][0]["source_id"] == "data"
    with pytest.raises(ValueError, match="wrong manifest"):
        read_manifest(path, sha, "DEV")
    (tmp_path / "data.jsonl").write_text("changed\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        read_manifest(path, sha, "TRAIN")


@pytest.mark.parametrize("changes", [
    {"role": "EVAL"}, {"source_family": "unknown"}, {"accepted_for_training": False},
    {"record_id": ""}, {"source_id": "forged"},
])
def test_rejects_unauthorized_or_malformed_chat(tmp_path, changes):
    path, sha = fixture(tmp_path, "TRAIN", chat(**changes))
    with pytest.raises(ValueError):
        read_manifest(path, sha, "TRAIN")


def test_dev_disjointness_checks_content_not_only_ids(tmp_path):
    train_path, train_sha = fixture(tmp_path, "TRAIN", chat(), "train")
    dev_path, dev_sha = fixture(tmp_path, "DEV", chat("DEV"), "dev")
    train = read_manifest(train_path, train_sha, "TRAIN")
    dev = read_manifest(dev_path, dev_sha, "DEV")
    with pytest.raises(ValueError, match="overlap"):
        verify_train_dev_disjoint(train, dev)
    dev_path, dev_sha = fixture(tmp_path, "DEV", chat("DEV", turns=[["user", "different"], ["assistant", "unique"]]), "dev")
    verify_train_dev_disjoint(train, read_manifest(dev_path, dev_sha, "DEV"))
