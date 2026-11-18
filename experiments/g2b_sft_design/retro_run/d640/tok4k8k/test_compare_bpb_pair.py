import copy
import hashlib
import json

import pytest

from compare_bpb_pair import compare, PANELS, PIN

BASE, CAND = "a" * 64, "b" * 64


def fixtures():
    pins = json.loads(PIN.read_bytes())["arms"]
    records = [{"row": f"{p}:{i}", "panel": p, "bytes": 100, "ans_nll_sum": 51.0,
                "clean_end": i % 3 == 1}
               for p, n in PANELS.items() for i in range(1, n + 1)]
    manifest = sorted([r["row"], r["panel"], r["bytes"]] for r in records)
    digest = hashlib.sha256(json.dumps(manifest, separators=(",", ":")).encode()).hexdigest()
    for pin in pins.values():
        pin.update(answer_bytes=len(records) * 100, row_byte_manifest_sha256=digest)
    base = dict(pins["8192"], evaluation_kind="trained", checkpoint_sha256=BASE, rows=records)
    cand = dict(pins["4096"], evaluation_kind="trained", checkpoint_sha256=CAND,
                rows=[dict(r, ans_nll_sum=49.0, clean_end=True) for r in reversed(records)])
    return base, cand, pins


def test_paired_resamples_preserve_order_invariance_and_orientation():
    b, c, p = fixtures()
    result = compare(b, c, BASE, CAND, p, draws=20)
    assert result["pooled"]["rows"] == 486
    assert result["pooled"]["candidate_bpb_improvement_pct"] == pytest.approx(100 * 2 / 51)
    assert result["pooled"]["candidate_clean_ending_delta_pp"] > 60
    c["rows"].reverse()
    assert result == compare(b, c, BASE, CAND, p, draws=20)


@pytest.mark.parametrize("field,value,message", [
    ("evaluation_kind", "random-smoke", "trained checkpoint"),
    ("checkpoint_sha256", "f" * 64, "trained checkpoint"),
    ("gen_max", 64, "scoring ABI"),
    ("scoring_abi", "shifted", "scoring ABI"),
    ("tokenizer_sha256", "c" * 64, "pinned arm"),
])
def test_requires_pinned_trained_and_matched_eval(field, value, message):
    b, c, p = fixtures()
    c[field] = value
    with pytest.raises(ValueError, match=message):
        compare(b, c, BASE, CAND, p, draws=1)


@pytest.mark.parametrize("mode,message", [
    ("missing", "incomplete"),
    ("duplicate", "duplicate row"),
    ("substitution", "sealed row/byte identity"),
    ("byte_swap", "sealed row/byte identity"),
    ("bad_nll", "invalid answer"),
    ("bad_eos", "invalid answer"),
])
def test_requires_complete_valid_panel(mode, message):
    b, c, p = fixtures()
    c = copy.deepcopy(c)
    if mode == "missing":
        c["rows"].pop()
    elif mode == "duplicate":
        c["rows"][1] = c["rows"][0]
    elif mode == "substitution":
        c["rows"][0]["row"] = "panel391:400"
    elif mode == "byte_swap":
        c["rows"][0]["bytes"] += 1
        c["rows"][1]["bytes"] -= 1
    elif mode == "bad_nll":
        c["rows"][0]["ans_nll_sum"] = float("nan")
    else:
        c["rows"][0]["clean_end"] = 1
    with pytest.raises(ValueError, match=message):
        compare(b, c, BASE, CAND, p, draws=1)


def test_actual_sealed_row_manifest_if_mounted():
    from pathlib import Path
    h = Path('/Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1')
    if not h.is_dir():
        pytest.skip('private eval panels not mounted')
    pin = json.loads(PIN.read_bytes())["arms"]["8192"]
    records = []
    for file, panel, key in [('fixed95_references.jsonl', 'fixed95', 'neutral_reference'),
                             ('panel391.jsonl', 'panel391', 'answer')]:
        raw = (h / file).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == pin["panel_sha256"][file]
        records += [{"row": f"{panel}:{i}", "panel": panel, "bytes": len(json.loads(line)[key].encode()),
                     "ans_nll_sum": 1.0, "clean_end": False}
                    for i, line in enumerate(raw.decode().split('\n'), 1) if line]
    common = dict(pin, evaluation_kind="trained", rows=records)
    report = compare(dict(common, checkpoint_sha256=BASE), dict(common, checkpoint_sha256=CAND),
                     BASE, CAND, {"8192": pin}, draws=1)
    assert report["pooled"]["answer_bytes"] == 76355
