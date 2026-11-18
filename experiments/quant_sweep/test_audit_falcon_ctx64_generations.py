import json

import pytest

from experiments.quant_sweep.audit_falcon_ctx64_generations import compare, load_rows


def test_key_pairing_not_file_order_and_truncation_is_not_exact():
    ref = {"a": {"gen_ids": [2, 3]}, "b": {"gen_ids": [4]}}
    got = {
        "b": {"gen_ids": [5], "exact": False, "prefix": 0, "match": 0},
        "a": {"gen_ids": [2], "exact": False, "prefix": 1, "match": .5},
    }
    metrics, exact = compare(ref, got)
    assert exact == {"a": False, "b": False}
    assert metrics["strict_prefix_only"] == metrics["shorter"] == metrics["first_token_diff"] == 1
    assert metrics["exact"] == 0 and metrics["position_match"] == .25
    got["a"]["exact"] = True
    with pytest.raises(ValueError, match="saved pair metrics"):
        compare(ref, got)
    with pytest.raises(ValueError, match="prompt keys"):
        compare(ref, {"b": got["b"]})


@pytest.mark.parametrize("rows", [
    [{"i": 1, "gen_ids": [1]}, {"i": 1, "gen_ids": [2]}],
    [{"i": 1, "gen_ids": [True]}, {"i": 2, "gen_ids": [2]}],
    [{"i": 1, "gen_ids": [32768]}, {"i": 2, "gen_ids": [2]}],
    [{"i": 1, "gen_ids": [1] * 37}, {"i": 2, "gen_ids": [2]}],
])
def test_reject_invalid_rows(rows):
    raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
    with pytest.raises(ValueError):
        load_rows(raw, "i", 2)
    with pytest.raises(ValueError, match="unterminated"):
        load_rows(raw[:-1], "i", 2)
