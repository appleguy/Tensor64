#!/usr/bin/env python3
"""Tests for fit_rebalance_v1.py (SCO-826): the deterministic oversample rule,
training-iterator construction, determinism-gate and verdict logic, a small
end-to-end BPE determinism/divergence check, and output-consistency checks on
the private write-once run directory (skipped when it does not exist yet).

Run standalone (<=5 min, CPU-only):  .venv/bin/python -B test_fit_rebalance_v1.py
or under pytest from the followups directory.
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import fit_rebalance_v1 as fr
import study

OUT = Path("/Volumes/NVM/Tensor64-Private/working/overnight-sco574-qwen/SCO-826")


# --- oversample rule -------------------------------------------------------

def test_markdown_marker_reasons():
    assert fr.markdown_reasons("see ```python\nprint(1)\n```") == ["code_fence"]
    assert fr.markdown_reasons("first\n---\nsecond") == ["hr_or_table"]
    assert fr.markdown_reasons("visit https://example.org now") == ["url"]
    assert fr.markdown_reasons("a | b | c") == ["table_pipe"]
    assert fr.markdown_reasons("# Heading\nbody") == ["heading"]
    assert fr.markdown_reasons("plain text only") == []


def test_heading_regex_requires_line_start():
    # A mid-line # (even "#42" at a word boundary) does not trigger; a line
    # starting with # (even a non-heading like "#42") does, per the documented
    # regex (?m)^#.
    assert fr.markdown_reasons("issue #42 is open") == []
    assert "heading" in fr.markdown_reasons("issue\n#42 is open")
    assert "heading" in fr.markdown_reasons("\n#42")


def test_caps_threshold_boundary():
    two = "I visited Paris and London today."
    three = "I visited Paris and Berlin and London today."
    assert fr.non_sentence_initial_capitalized_words(two) == 2
    assert fr.non_sentence_initial_capitalized_words(three) == 3
    assert fr.oversample_reasons(two) == []
    assert fr.oversample_reasons(three) == ["proper_names_caps3"]


def test_sentence_initial_capitals_excluded():
    all_sentence_initial = "Hello world. Hello world. Hello world."
    assert fr.non_sentence_initial_capitalized_words(all_sentence_initial) == 0
    assert fr.oversample_reasons(all_sentence_initial) == []
    # "I" is a capitalized word but sentence-initial, so it never counts.
    assert fr.non_sentence_initial_capitalized_words("I saw Fox and Dog.") == 2
    # A capital after "." is sentence-initial and excluded.
    assert fr.non_sentence_initial_capitalized_words("End. Paris follows.") == 0


def test_oversample_reasons_combines_markers_and_caps():
    text = "# t with Paris and Berlin and London inside a | table |"
    reasons = fr.oversample_reasons(text)
    assert "heading" in reasons and "table_pipe" in reasons and "proper_names_caps3" in reasons


# --- training iterator -----------------------------------------------------

def _synthetic_tr():
    rows = [
        {"id": "a", "text": "plain prose sentence one."},
        {"id": "b", "text": "# heading here"},
        {"id": "c", "text": "plain prose sentence two."},
        {"id": "d", "text": "visit https://x.example today"},
    ]
    return rows


def test_training_texts_counts_and_order():
    tr = _synthetic_tr()
    sel = fr.select_oversample(tr)
    assert [i for i, _, _ in sel] == [1, 3]
    base = [r["text"] for r in tr]
    assert fr.training_texts(tr, sel, 1) == base
    extra = [base[1], base[3]]
    assert fr.training_texts(tr, sel, 2) == base + extra
    assert fr.training_texts(tr, sel, 4) == base + extra * 3


def test_oversample_stats_fractions():
    tr = _synthetic_tr()
    sel = fr.select_oversample(tr)
    st = fr.oversample_stats(tr, sel)
    assert st["messages"] == 2 and st["total_train_messages"] == 4
    assert st["message_fraction"] == 0.5
    assert st["bytes"] == sum(len(r["text"].encode()) for _, r, _ in sel)
    assert 0.0 < st["byte_fraction"] < 1.0


# --- gate and verdict logic --------------------------------------------------

def test_determinism_gate_branches():
    good = fr.determinism_gate(fr.RECORDED_K1_SHA, fr.RECORDED_K1_DEV_TOKENS)
    assert good["sha_match"] and good["dev_token_match"] and good["pass"]
    sha_only = fr.determinism_gate("0" * 64, fr.RECORDED_K1_DEV_TOKENS)
    assert not sha_only["sha_match"] and sha_only["dev_token_match"] and sha_only["pass"]
    dev_only = fr.determinism_gate(fr.RECORDED_K1_SHA, fr.RECORDED_K1_DEV_TOKENS + 1)
    assert dev_only["sha_match"] and not dev_only["dev_token_match"] and dev_only["pass"]
    neither = fr.determinism_gate("0" * 64, fr.RECORDED_K1_DEV_TOKENS + 1)
    assert not neither["pass"] and "policy" in neither


def test_arm_verdict_branches():
    k1 = 10.0
    mellum = 4.0
    v = fr.arm_verdict(4.1, 9.97, k1, mellum)  # overtakes, 0.3% loss
    assert v["overtakes_mellum_panel2_pooled"] and v["acceptable_overtake_without_gt_half_pct_dev_loss"]
    assert abs(v["dev_loss_vs_k1_pct"] - 0.3) < 1e-9
    v = fr.arm_verdict(4.1, 9.94, k1, mellum)  # overtakes, 0.6% loss
    assert v["overtakes_mellum_panel2_pooled"] and not v["acceptable_overtake_without_gt_half_pct_dev_loss"]
    v = fr.arm_verdict(3.9, 9.97, k1, mellum)  # no overtake
    assert not v["overtakes_mellum_panel2_pooled"] and not v["acceptable_overtake_without_gt_half_pct_dev_loss"]
    v = fr.arm_verdict(4.1, 10.05, k1, mellum)  # overtakes, dev improved
    assert v["acceptable_overtake_without_gt_half_pct_dev_loss"] and v["dev_loss_vs_k1_pct"] < 0.0
    v = fr.arm_verdict(None, 9.97, k1, mellum)
    assert not v["overtakes_mellum_panel2_pooled"]


# --- small end-to-end BPE ----------------------------------------------------

def _mini_corpus():
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
    texts = []
    for i in range(120):
        texts.append("The %s went to %s with a note about %s on day %d."
                     % (words[i % 8], words[(i + 3) % 8], words[(i + 5) % 8], i % 9))
    for i in range(20):
        texts.append("# Report %d\n\n- one item\n- two items\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n"
                     "See https://example.org for the Paris Berlin London index." % (i % 5))
    return texts


def test_small_bpe_deterministic_k1_and_divergent_k2():
    texts = _mini_corpus()
    tr = [{"id": str(i), "text": t} for i, t in enumerate(texts)]
    sel = fr.select_oversample(tr)
    assert len(sel) > 0
    k1 = fr.training_texts(tr, sel, 1)
    k2 = fr.training_texts(tr, sel, 2)
    assert len(k2) == len(k1) + len(sel)
    tok1a = study.native_tokenizer(k1, 128)
    tok1b = study.native_tokenizer(k1, 128)
    tok2 = study.native_tokenizer(k2, 128)
    s1a, s1b, s2 = (study.sha(tok.to_str().encode()) for tok in (tok1a, tok1b, tok2))
    assert s1a == s1b, "k=1 refit must be deterministic"
    assert s2 != s1a, "k=2 oversampling must change the fitted tokenizer"
    sample = texts[0]
    for tok in (tok1a, tok2):
        ids = tok.encode(sample, add_special_tokens=False).ids
        assert tok.decode(ids, skip_special_tokens=False) == sample, "roundtrip failed"


# --- output consistency (only when the private run exists) -------------------

def test_outputs_consistency():
    if not OUT.exists():
        print("SKIP outputs consistency (no run dir yet)")
        return
    res = json.loads((OUT / "results.json").read_text())
    gate = res["determinism_gate"]
    assert gate["pass"] and gate["sha_match"] and gate["dev_token_match"]
    assert res["baseline_comparison"] == "VALID"
    arms = {a["k"]: a for a in res["arms"]}
    assert arms[1]["tokenizer_sha256"] == fr.RECORDED_K1_SHA
    shas = [arms[k]["tokenizer_sha256"] for k in (1, 2, 4)]
    assert len(set(shas)) == 3, "all three arms must be distinct tokenizers"
    for k in (1, 2, 4):
        assert arms[k]["abi_pass"] is True
        assert arms[k]["boundary_failures"] == []
    assert all(res["mellum_panel2"]["exact_match"].values())
    # verdict consistency: acceptable only when overtake and <=0.5% dev loss
    for k in (2, 4):
        v = arms[k]["verdict"]
        expected = bool(v["overtakes_mellum_panel2_pooled"]
                        and v["dev_loss_vs_k1_pct"] is not None
                        and v["dev_loss_vs_k1_pct"] <= 0.5)
        assert v["acceptable_overtake_without_gt_half_pct_dev_loss"] is expected
    assert res["verdict"]["acceptable_arms"] == [
        "rebalance_k%d" % k for k in (2, 4)
        if arms[k]["verdict"]["acceptable_overtake_without_gt_half_pct_dev_loss"]]
    # CSV: header + 3 arm rows
    lines = (OUT / "arm_table_v1.csv").read_text().strip().splitlines()
    assert len(lines) == 4
    # manifest: every listed file exists with the recorded sha, and the
    # expected deliverable set is fully covered
    man = json.loads((OUT / "SHA256_MANIFEST.json").read_text())
    expected = set()
    for k in (1, 2, 4):
        n = "rebalance_k%d" % k
        expected.add(n + ".tokenizer.json")
        expected.add(n + ".result.json")
        expected |= {"%s_assets/%s" % (n, f) for f in fr.RUN01_ASSET_FILES}
    expected |= {"arm_table_v1.csv", "determinism_gate.json", "input_manifest.json",
                 "mellum_panel2.result.json", "oversample_rule.json",
                 "panel_admission.json", "results.json"}
    assert expected <= set(man), sorted(expected - set(man))
    for rel, meta in man.items():
        data = (OUT / rel).read_bytes()
        assert len(data) == meta["bytes"] and study.sha(data) == meta["sha256"], rel


def main():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print("PASS " + fn.__name__, flush=True)
    print("OK %d tests" % len(tests), flush=True)


if __name__ == "__main__":
    main()
