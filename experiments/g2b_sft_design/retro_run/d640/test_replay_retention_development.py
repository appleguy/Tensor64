import pytest

from experiments.g2b_sft_design.retro_run.d640 import replay_retention_development as r


def fixture():
    classes = [f for f in r.FAMILIES for _ in range(4)]
    return [dict(id=f"fixture-{i}", family=f, prompt=chr(65+i), allowed=["ok"])
            for i, f in enumerate(classes)]


@pytest.mark.parametrize("bad", [None, "duplicate", "control", "missing", "context"])
def test_prepare(monkeypatch, bad):
    def encode(_, text):
        if text == "special":
            return [r.EOS]
        return [ord(c) for c in text]
    monkeypatch.setattr(r, "text_ids", encode)
    rows = fixture()
    if bad is None:
        assert len(r.prepare(rows, None)) == 24
    else:
        if bad == "duplicate":
            rows[1]["prompt"] = rows[0]["prompt"]
        elif bad == "control":
            rows[1]["allowed"] = ["special"]
        elif bad == "missing":
            rows.pop()
        else:
            rows[1]["prompt"] = "A"*205
        with pytest.raises(ValueError):
            r.prepare(rows, None)


def test_requires_valid_terminal_and_exact_answer():
    assert r.exact_correct([90, r.EOS], " 7 ", ["7"])
    assert r.exact_correct([90, r.EOT], "7", ["7"])
    assert not r.exact_correct([90], "7", ["7"])
    assert not r.exact_correct([r.BOS, 90, r.EOT], "7", ["7"])
    assert not r.exact_correct([r.EOS], "", ["7"])
    assert not r.exact_correct([90, r.EOS], "The answer is 7.", ["7"])


def test_retained_validator_uses_prompt_as_token_index_list(tmp_path):
    import numpy as np
    q6 = tmp_path / "q6.bin"
    scores = np.zeros(8192, dtype=">i4")
    scores[r.EOS] = 100
    scores.tofile(q6)
    prefix = (r.BOS, r.USER, 77, r.EOT, r.ASSISTANT)
    zeros = " ".join(["00000000"]*5)
    assert r.validate_trace(f"0 {r.ASSISTANT} {r.EOS} {zeros} 0\n", q6, list(prefix), r.CAP, 0) == [r.EOS]
