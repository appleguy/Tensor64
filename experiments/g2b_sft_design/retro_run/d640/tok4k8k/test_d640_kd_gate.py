import copy
import json

import pytest

from compare_bpb_pair import PIN
import d640_kd_gate as g
from d640_kd_gate import HERE, decide, file_sha, leakage, missing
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
    import compare_bpb_pair
    monkeypatch.setattr(g, "compare", lambda *a, **k: compare_bpb_pair.compare(*a[:4], fixtures()[2], draws=20))
    return decide(r, b, c)


def assert_closed(out):
    assert out["decision"] == "no-go" and out["incumbent"] == "ce"
    assert out["authorizes_lease"] is False and out["authorizes_promotion"] is False
    assert out["blocked_by_unimplemented_certifiers"] and "lease_trigger" not in out


def test_synthetic_pins_and_self_declared_booleans_cannot_authorize():
    out = decide(recipe())  # every pin SHA-shaped, every boolean true, tail/tau self-asserted
    assert missing(recipe()) is None
    assert_closed(out)
    assert out["first_missing_receipt"] == "independent byte-level certifiers"


def test_fabricated_passing_outcome_cannot_authorize(monkeypatch):
    r, b, c = paired(40.0)  # ~21% fabricated gain, perfect ending
    out = run(r, b, c, monkeypatch)
    assert out["paired_diagnostic"]["guards_clear_on_reported_numbers"] is True
    assert_closed(out)


def test_small_gain_or_worse_ending_diagnostic_fails(monkeypatch):
    for nll, clean in ((50.5, True), (45.0, False)):
        r, b, c = paired(nll, clean)
        b["rows"] = [dict(x, clean_end=True) for x in b["rows"]]
        out = run(r, b, c, monkeypatch)
        assert out["paired_diagnostic"]["guards_clear_on_reported_numbers"] is False
        assert_closed(out)


def test_cross_tokenizer_is_unsupported_not_authorized():
    r = recipe()
    r["challenger"]["teacher"]["tokenizer_sha256"] = H("9")
    out = decide(r)
    assert out["arm_kind"] == "cross_tokenizer_unsupported" and out["first_missing_receipt"].endswith("tokenizer_sha256")
    assert_closed(out)


def test_unpaired_evidence_rejected(monkeypatch):
    r, b, c = paired(49.0)
    c["rows"] = c["rows"][:-1]
    with pytest.raises(ValueError):
        run(r, b, c, monkeypatch)
    r, b, c = paired(49.0)
    c["rows"][0]["bytes"] += 1
    with pytest.raises(ValueError):
        run(r, b, c, monkeypatch)


def test_file_sha_hashes_bytes_not_shapes(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"abc")
    assert file_sha(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
