import importlib.util
import json
from pathlib import Path
import sys

import pytest


SCRIPT = Path(__file__).with_name("g2_make_registry_v1.py")
SPEC = importlib.util.spec_from_file_location("g2_make_registry_v1", SCRIPT)
registry_tool = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = registry_tool
SPEC.loader.exec_module(registry_tool)


def _pin(name, source, sha, license_name="cc-by-4.0", rev="rev-a"):
    return {
        "name": name,
        "repo": f"repo/{name}",
        "rev": rev,
        "path": f"data/{source}",
        "sha256": sha,
        "license": license_name,
    }


def _jsonl(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": f"{source}:1", "text": "fixture"}) + "\n", encoding="utf-8")
    return str(path)


def test_registry_resolves_same_stem_by_source_and_preserves_first_appearance(tmp_path):
    stem = "train-00000-of-00234.parquet"
    a_sha = "a" * 64
    b_sha = "b" * 64
    pins = [
        _pin("second", stem, b_sha),
        _pin("first", stem, a_sha),
    ]
    second = _jsonl(tmp_path / "second" / "train-00000-of-00234.jsonl", "second0")
    first = _jsonl(tmp_path / "first" / "train-00000-of-00234.jsonl", "first0")

    registry = registry_tool.build_registry([second, first], pinned_entries=pins, inventory_entries=[])

    assert [source["name"] for source in registry["sources"]] == ["second0", "first0"]
    assert registry["shards"] == {
        f"first0/{stem}": {"lfs_sha256": a_sha},
        f"second0/{stem}": {"lfs_sha256": b_sha},
    }
    assert registry["policy"] == registry_tool.POLICY_V1


def test_existing_variant_uses_verified_inventory_hash(tmp_path):
    stem = "train-00000-of-00234.parquet"
    pin_sha = "a" * 64
    inventory_sha = "b" * 64
    pins = [_pin("corpus", stem, pin_sha)]
    existing = _jsonl(tmp_path / "train-00000-of-00234_existing.jsonl", "corpus0")
    inventory = [{"name": "corpus0", "remote_path": stem, "sha256": inventory_sha}]

    registry = registry_tool.build_registry([existing], pinned_entries=pins, inventory_entries=inventory)

    assert registry["shards"][f"corpus0/{stem}"]["lfs_sha256"] == inventory_sha


def test_ambiguous_source_stem_without_source_row_is_a_hard_error():
    stem = "train-00000-of-00234.parquet"
    pins = [_pin("alpha", stem, "a" * 64), _pin("beta", stem, "b" * 64)]

    missing = "first/train-00000-of-00234.jsonl"
    with pytest.raises(registry_tool.RegistryError, match=r"train-00000-of-00234\.jsonl: ambiguous source candidates"):
        registry_tool.build_registry([missing], pinned_entries=pins, inventory_entries=[])


def test_ambiguous_source_name_is_a_hard_error(tmp_path):
    stem = "train-00000-of-00234.parquet"
    pins = [
        _pin("corpus", stem, "a" * 64, rev="rev-a"),
        _pin("corpus", stem, "b" * 64, rev="rev-b"),
    ]
    filename = _jsonl(tmp_path / "same-name.jsonl", "corpus")

    with pytest.raises(registry_tool.RegistryError, match=r"same-name\.jsonl: ambiguous source name"):
        registry_tool.build_registry([filename], pinned_entries=pins, inventory_entries=[])


def test_missing_pin_sha_names_the_requested_file(tmp_path, monkeypatch, capsys):
    stem = "train-00000-of-00234.parquet"
    pins = [_pin("corpus", stem, "not-a-sha")]
    filename = _jsonl(tmp_path / "missing-pin.jsonl", "corpus0")

    monkeypatch.setattr(registry_tool, "load_pinned_entries", lambda: pins)
    monkeypatch.setattr(registry_tool, "load_inventory_entries", lambda: [])
    output = tmp_path / "registry.json"
    with pytest.raises(SystemExit) as exc:
        registry_tool.main([str(output), filename])

    assert exc.value.code == 2
    assert "missing-pin.jsonl: no pinned sha256" in capsys.readouterr().err
    assert not output.exists()


def test_g1_policy_license_wording_is_frozen():
    assert registry_tool.SOURCE_METADATA_V1["cosmopedia0"]["license"] == (
        "ODC-BY corpus; generator Mixtral-8x7B-Instruct"
    )


def test_g4a_shard_resolution(tmp_path):
    stem = "common_corpus_10__subset_100_2.parquet"
    sha = "c" * 64
    pin = {
        "name": "common_corpus",
        "repo": "PleIAs/common_corpus",
        "rev": "307910e4a7a8f94d13f9f8266453663675034638",
        "path": "common_corpus_10/subset_100_2.parquet",
        "sha256": sha,
        "license": "CC0",
    }
    filename = tmp_path / "common_corpus_10__subset_100_2.jsonl"
    filename.write_text(
        json.dumps({
            "id": "normalized_g1_v1:common_corpus:sn83030214_1881-07-29_1_5_1",
            "meta": {"source": "common_corpus"},
            "text": "sample text",
        })
        + "\n",
        encoding="utf-8",
    )

    registry = registry_tool.build_registry([str(filename)], pinned_entries=[pin], inventory_entries=[])

    assert [s["name"] for s in registry["sources"]] == ["common_corpus0"]
    assert registry["sources"][0]["license"] == "CC0"
    assert registry["sources"][0]["revision"] == "307910e4a7a8f94d13f9f8266453663675034638"
    assert registry["shards"] == {
        f"common_corpus0/{stem}": {"lfs_sha256": sha},
    }

