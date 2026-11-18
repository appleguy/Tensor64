import copy
import json
from pathlib import Path

import pytest

from experiments.g2b_sft_design.retro_run.d640 import eval_tinystories_continuation as e


def rows():
    path = Path(__file__).with_name("fresh_story_openings_v1.jsonl")
    e.pinned(path, e.FRESH_PANEL)
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_authored_panel_order_and_12_distinct_prefixes(monkeypatch):
    panel = rows()
    as_tokens = {r["prompt"]: [e.BOS, 100+i] for i, r in enumerate(panel)}
    monkeypatch.setattr(e, "document", lambda _, s: (as_tokens[s], None))
    assert e.authored_prefixes(panel, None) == list(as_tokens.values())


@pytest.mark.parametrize("mutation", ["id", "family", "length", "duplicate", "control"])
def test_bad_authored_panel_fails_closed(monkeypatch, mutation):
    panel = copy.deepcopy(rows())
    if mutation == "id":
        panel[2]["id"] = panel[0]["id"]
    elif mutation == "family":
        panel[2]["family"] = panel[8]["family"]
    elif mutation == "length":
        panel[2]["prompt"] = "It was nice."
    as_tokens = {r["prompt"]: [e.BOS, 100+i] for i, r in enumerate(panel)}
    if mutation == "duplicate":
        as_tokens[panel[1]["prompt"]] = as_tokens[panel[0]["prompt"]]
    if mutation == "control":
        as_tokens[panel[1]["prompt"]] = [e.BOS, e.EOS]
    monkeypatch.setattr(e, "document", lambda _, s: (as_tokens[s], None))
    with pytest.raises(ValueError):
        e.authored_prefixes(panel, None)
