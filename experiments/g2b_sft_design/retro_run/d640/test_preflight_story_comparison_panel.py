from copy import deepcopy

import pytest

from experiments.g2b_sft_design.retro_run.d640 import preflight_story_comparison_panel as panel


def fixture(monkeypatch):
    def tokens(_, s):
        return [panel.BOS] + [len(panel.NAMES) + 1] * len(s.split()), None

    monkeypatch.setattr(panel, "document", tokens)
    return [
        dict(id=f"{k}-{i}", work_id=f"work-{k}-{i}", family=k,
             parts={"prompt": f"Prompt {k}{i} has ordinary words here and ends {k}{i}.",
                    **({"reference": f"Reference {k}{i} ends with five different words {k}{i}."}
                       if k in {"eos", "retention"} else {})})
        for k, count in panel.COUNTS.items() for i in range(count)
    ]


def test_panel_counts_and_disjointness(monkeypatch):
    rows = fixture(monkeypatch)
    assert panel.audit(rows, None)["eos"]["count"] == 12
    for mutated in (rows[:-1], rows + [rows[0]]):
        with pytest.raises(ValueError):
            panel.audit(mutated, None)
    with pytest.raises(ValueError, match="normalized 8-word reuse"):
        panel.audit(rows, None, exposed=[{"prompt": rows[0]["parts"]["prompt"]}])


def test_panel_refuses_reuse_and_absent_reference(monkeypatch):
    rows = fixture(monkeypatch)
    alternate = deepcopy(rows)
    alternate[3]["parts"] = alternate[0]["parts"]
    with pytest.raises(ValueError, match="normalized 8-word reuse"):
        panel.audit(alternate, None)
    alternate = deepcopy(rows)
    del alternate[-1]["parts"]["reference"]
    with pytest.raises(ValueError, match="invalid panel text parts"):
        panel.audit(alternate, None)
