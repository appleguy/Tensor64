import json
from pathlib import Path

import pytest

pytest.importorskip("tokenizers")
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import template_token_cost_v1 as t  # noqa: E402

RESULT = Path(__file__).resolve().parent / "template_token_cost_v1_RESULT.json"


def test_recorded_result_reproduces():
    assert t.run() == json.loads(RESULT.read_text())


def test_proposed_template_never_shorter():
    res = json.loads(RESULT.read_text())
    for name in t.SETS:
        assert res[name]["proposed_fewer"] == 0
        assert res[name]["proposed_overhead"] == 5.0


def test_set_sizes_match_repo_notes():
    res = json.loads(RESULT.read_text())
    assert res["ifeval_en_paraphrase_v1.jsonl"]["n"] == 200
    assert res["ifeval_en_lite_120_v1.jsonl"]["n"] == 120
