import pytest

from experiments.g2b_sft_design.posttrain.audit_lfm3_shard_inventory import inventory


def test_presence_is_not_admission(tmp_path):
    (tmp_path / "rates.tsv").write_text("a\t2\t3\t1\t3\t1\nb\t2\t3\t1\t3\t1\n")
    for file in ("a.top32.bin", "a.top32.bin.part", "b.top32.bin.part", "c.top32.jsonl"):
        (tmp_path / file).write_bytes(b"x")
    (tmp_path / "d.top32.bin").touch()
    result = inventory(tmp_path)
    assert result["rate_entries"] == 2
    assert result["groups"] == {
        "rate_and_nonempty_final": {
            "a": {"logged_docs": 2, "logged_native_rows": 3, "format": "bin", "bytes": 1},
        },
        "rate_only": {"b": {"logged_docs": 2, "logged_native_rows": 3}},
        "nonempty_final_only": {"c": {"format": "jsonl", "bytes": 1}},
        "empty_final": {"d": {"format": "bin", "bytes": 0}},
        "partial": {"a.top32.bin.part": 1, "b.top32.bin.part": 1},
    }


@pytest.mark.parametrize("problem", ["duplicate", "dual format", "symlink", "malformed"])
def test_reject_ambiguous_inventory(tmp_path, problem):
    row = "a\t2\t3\t1\t3\t1\n"
    (tmp_path / "rates.tsv").write_text({
        "duplicate": row * 2, "malformed": "a\n",
    }.get(problem, row))
    if problem == "dual format":
        (tmp_path / "a.top32.bin").touch()
        (tmp_path / "a.top32.jsonl").touch()
    if problem == "symlink":
        (tmp_path / "a.top32.bin").symlink_to(tmp_path / "rates.tsv")
    with pytest.raises(ValueError):
        inventory(tmp_path)
