import copy
import json

import pytest

from compare_bpb_pair import PIN
from d640_kd_gate import HERE, evidence, leakage, missing
from test_compare_bpb_pair import fixtures

H = lambda c: c * 64


def recipe():
    r = json.loads((HERE / "d640_sealed_kd_recipe.json").read_text())
    ch, ev = r["challenger"], r["challenger"]["event_semantics"]
    ch["teacher"].update(tokenizer_sha256=r["student"]["tokenizer_sha256"], checkpoint_sha256=H("1"), template_sha256=H("2"))
    ev.update(same_context=True, full_head_unfiltered_topk=True, probability_precision="exact",
              id_to_event_partition_sha256=H("3"), topk_rank_receipt_sha256=H("4"), tau=0.01, tail_mass_upper_bound=0.02)
    r["shared"].update(base_checkpoint_sha256=H("5"), text_bytes=10, optimizer_steps=5)
    r["control"]["checkpoint_sha256"], ch["checkpoint_sha256"] = H("a"), H("b")
    r["train_row_sha256_file"] = "x"
    return r


def test_shipped_recipe_is_no_go_at_teacher_tokenizer():
    r = json.loads((HERE / "d640_sealed_kd_recipe.json").read_text())
    assert missing(r) == ("challenger.teacher.tokenizer_sha256",
                          "teacher tokenizer != student tokenizer; support is not event probability")


def test_complete_recipe_passes_static_checks():
    assert missing(recipe()) is None


@pytest.mark.parametrize("edit,path", [
    (lambda r: r["student"].update(tokenizer_sha256=H("0")), "student.tokenizer_sha256"),
    (lambda r: r["panel"].update(answer_bytes=76354), "panel"),  # row/byte shift
    (lambda r: r["challenger"]["event_semantics"].update(tail_mass_upper_bound=None), "challenger.event_semantics.tail_mass_upper_bound"),
    (lambda r: r["challenger"]["event_semantics"].update(full_head_unfiltered_topk=False), "challenger.event_semantics"),
    (lambda r: r["challenger"]["event_semantics"].update(probability_precision="rounded-logprob"), "challenger.event_semantics.probability_precision"),
    (lambda r: r["challenger"].update(checkpoint_sha256=H("a")), "challenger.checkpoint_sha256"),
    (lambda r: r["shared"].update(checkpoint_selection="best"), "shared.checkpoint_selection"),
    (lambda r: r.update(train_row_sha256_file=None), "train_row_sha256_file"),
])
def test_static_no_go(edit, path):
    r = recipe()
    edit(r)
    assert missing(r)[0] == path


def test_leakage_rejected():
    with pytest.raises(ValueError, match="leakage"):
        leakage(["a", "b"], ["b"])
    leakage(["a"], ["b"])


def paired(gain_nll, clean=True):
    b, c, pins = fixtures()
    r = recipe()
    r["student"].update(vocab="8192")
    b["checkpoint_sha256"], c["checkpoint_sha256"] = H("a"), H("b")
    c.update(pins["8192"], evaluation_kind="trained")
    c["rows"] = [dict(x, ans_nll_sum=gain_nll, clean_end=clean) for x in b["rows"]]
    return r, b, c


def run(r, b, c, monkeypatch):
    import d640_kd_gate as g
    real = json.loads(PIN.read_text())
    monkeypatch.setattr(g, "compare", lambda *a, **k: __import__("compare_bpb_pair").compare(*a[:4], fixtures()[2], draws=20))
    return g.evidence(r, b, c)


def test_gain_passes_and_emits_lease(monkeypatch):
    r, b, c = paired(49.0)
    out = run(r, b, c, monkeypatch)
    assert out["decision"] == "kd-passes-paired-guards" and out["lease_trigger"]


def test_small_gain_or_worse_ending_keeps_ce(monkeypatch):
    for nll, clean in ((50.5, True), (45.0, False)):
        r, b, c = paired(nll, clean)
        b["rows"] = [dict(x, clean_end=True) for x in b["rows"]]
        assert run(r, b, c, monkeypatch)["decision"] == "keep-ce"


def test_unpaired_evidence_rejected(monkeypatch):
    r, b, c = paired(49.0)
    c["rows"] = c["rows"][:-1]
    with pytest.raises(ValueError):
        run(r, b, c, monkeypatch)
    r, b, c = paired(49.0)
    c["rows"][0]["bytes"] += 1
    with pytest.raises(ValueError):
        run(r, b, c, monkeypatch)
