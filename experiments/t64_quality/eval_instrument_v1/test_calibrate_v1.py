"""Unit tests for calibrate.py: every pass and fail branch of the three tests, on synthetic per-item dumps.

Synthetic dumps carry the real row fields (`span_nll`, `span_bytes`, `correct`, `n_choices`, `view`) and are written with
`nll_dump.write_items`, so the whole file path (load, view filter, alignment, bootstrap, verdict) is exercised. Shifts are
in nats per item (5 bytes per item, so 0.4 nat is about 0.115 bits per byte); item noise is small so intervals are tight.
The last test runs the CPU toy dry run with small settings and asserts only robust properties.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.t64_quality.eval_instrument_v1 import calibrate as C, dry_run_toy_v1 as D, nll_dump as N, public_sets as S

N_ITEMS = 400
REPS = 300
BYTES = 5


def _ids(name, n):
    return [f"{name}/{i:04d}" for i in range(n)]


def _dump(path, name, shift, rng, *, n=N_ITEMS, correct=None, n_choices=4, views=None, base=None, sha="synthetic"):
    """One items.jsonl: span_nll = common per-item base + shift + small item noise."""
    ids = _ids(name, n)
    base = np.full(n, 3.0) if base is None else base
    rows = []
    for i, iid in enumerate(ids):
        row = {"id": iid, "source": name, "category": name, "span_nll": float(base[i] + shift + rng.normal(0, 0.05)),
               "span_tokens": 3, "span_bytes": BYTES}
        if views is not None:
            row["view"] = views[i]
        if correct is not None:
            row["correct"] = int(correct[i])
            row["n_choices"] = n_choices
        rows.append(row)
    N.write_items(path, {"set": name, "set_sha256": sha, "n_rows": n}, rows)
    return str(path)


def _exact_correct(rng, n, k):
    """Exactly k of n correct, random positions (no sampling noise in the accuracy)."""
    v = np.zeros(n, dtype=int)
    v[rng.permutation(n)[:k]] = 1
    return v


def _spec(tmp_path, ladder_shifts, seed_shifts, *, name="set", acc_ladder=None, acc_seeds=None, tokens=None,
          views=None, chance=None, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    base = rng.normal(3.0, 0.6, N_ITEMS)
    ladder, seeds = [], []
    for i, sh in enumerate(ladder_shifts):
        label = f"L{i}"
        cor = None if acc_ladder is None else _exact_correct(rng, N_ITEMS, int(acc_ladder[i] * N_ITEMS))
        ladder.append({"label": label, "tokens": (tokens or [10 ** (i + 3) for i in range(len(ladder_shifts))])[i],
                       "items": {name: _dump(tmp_path / label / f"{name}.jsonl", name, sh, rng, correct=cor,
                                             views=views, base=base)}})
    for i, sh in enumerate(seed_shifts):
        label = f"S{i}"
        cor = None if acc_seeds is None else _exact_correct(rng, N_ITEMS, int(acc_seeds[i] * N_ITEMS))
        seeds.append({"label": label, "items": {name: _dump(tmp_path / label / f"{name}.jsonl", name, sh, rng,
                                                            correct=cor, views=views, base=base)}})
    spec = {"ladder": ladder, "seeds": seeds}
    if chance is not None:
        spec["chance"] = chance
    return spec


GOOD_LADDER = [0.0, -0.4, -0.8]
SEEDS_4 = [-0.8, -0.8, -0.8, -0.8]


def _bpb(report, name="set"):
    return report["evals"][name]["forms"]["bpb"]


# ---- the three tests, bits-per-byte form -------------------------------------------------------------------------

def test_all_pass_enters_decision_set(tmp_path):
    rep = C.calibrate(_spec(tmp_path, GOOD_LADDER, SEEDS_4), reps=REPS)
    f = _bpb(rep)
    assert f["positive_control"]["status"] == "PASS" and f["positive_control"]["all_pairs_improve_with_ci"]
    assert f["negative_control"]["status"] == "PASS" and f["negative_control"]["false_accepts"] == 0
    assert f["floor_check"] is None  # bits per byte has no chance level
    assert f["verdict"]["decision"] == "ENTERS_DECISION_SET"
    assert rep["decision_set"] == ["set:bpb"] and rep["dropped"] == {}
    assert f["lower_is_better"] is True
    json.dumps(rep)  # the report must serialise
    assert set(rep["inputs_sha256"]) == {"L0", "L1", "L2", "S0", "S1", "S2", "S3"}


def test_ladder_out_of_order_fails_positive(tmp_path):
    rep = C.calibrate(_spec(tmp_path, [0.0, -0.8, -0.4], SEEDS_4), reps=REPS)
    f = _bpb(rep)
    assert f["positive_control"]["status"] == "FAIL" and not f["positive_control"]["all_pairs_improve_with_ci"]
    assert f["positive_control"]["pairs"][1]["improves"] is False
    assert f["verdict"]["decision"] == "NO_SIGNAL_AT_THIS_SIZE"
    assert "positive control failed" in f["verdict"]["reasons"][0]
    assert rep["decision_set"] == [] and "set:bpb" in rep["dropped"]


def test_flat_ladder_step_fails_positive_on_interval(tmp_path):
    # the second step is a hair (0.003 nat against a paired interval about 0.007 wide): whatever the sign of its point
    # estimate, the interval includes zero, so the ladder is not ordered with intervals
    rep = C.calibrate(_spec(tmp_path, [0.0, -0.8, -0.803], SEEDS_4), reps=REPS)
    p = _bpb(rep)["positive_control"]
    assert p["pairs"][0]["ci_excludes_zero_improving"] is True
    assert p["pairs"][1]["ci_excludes_zero_improving"] is False
    assert p["status"] == "FAIL" and p["all_pairs_improve_with_ci"] is False


def test_small_spread_against_seed_noise_fails_positive(tmp_path):
    # ordered ladder with clear intervals, but the seed spread (SD 0.1 nat) is more than a third of the ladder spread
    rep = C.calibrate(_spec(tmp_path, [0.0, -0.1, -0.2], [-0.2, -0.3, -0.1, -0.2]), reps=REPS)
    p = _bpb(rep)["positive_control"]
    assert p["all_pairs_improve_with_ci"] is True
    assert p["snr"] < C.SNR_MIN and p["status"] == "FAIL"
    assert _bpb(rep)["verdict"]["decision"] == "NO_SIGNAL_AT_THIS_SIZE"


def test_one_bad_seed_fails_negative(tmp_path):
    rep = C.calibrate(_spec(tmp_path, GOOD_LADDER, [-0.8, -0.8, -0.8, -0.4]), reps=REPS)
    f = _bpb(rep)
    n = f["negative_control"]
    assert f["positive_control"]["status"] == "PASS"  # seed SD 0.2 against spread 0.8: ratio 4 >= 3
    assert n["status"] == "FAIL" and n["false_accepts"] == 1 and n["ratio_ok"] is False
    assert n["ratio_to_ladder_spread"] > C.NEG_RATIO_MAX
    assert [r["candidate"] for r in n["leave_one_out"] if r["ACCEPT"]] == ["S3"]
    assert f["verdict"]["decision"] == "NO_SIGNAL_AT_THIS_SIZE"
    assert "negative control failed" in f["verdict"]["reasons"][0]


def test_two_seeds_are_partial_not_evaluable(tmp_path):
    rep = C.calibrate(_spec(tmp_path, GOOD_LADDER, [-0.8, -0.8]), reps=REPS)
    f = _bpb(rep)
    assert f["negative_control"]["status"] == "PARTIAL_2_SEEDS" and f["negative_control"]["ratio_ok"] is True
    assert f["verdict"]["decision"] == "NOT_EVALUABLE"
    assert rep["decision_set"] == []


def test_two_seeds_far_apart_fail(tmp_path):
    rep = C.calibrate(_spec(tmp_path, GOOD_LADDER, [-0.8, -0.4]), reps=REPS)
    assert _bpb(rep)["negative_control"]["status"] == "FAIL"
    assert _bpb(rep)["verdict"]["decision"] == "NO_SIGNAL_AT_THIS_SIZE"


@pytest.mark.parametrize("seed_shifts", [[], [-0.8]])
def test_zero_or_one_seed_is_undefined(tmp_path, seed_shifts):
    rep = C.calibrate(_spec(tmp_path, GOOD_LADDER, seed_shifts), reps=REPS)
    f = _bpb(rep)
    assert f["negative_control"]["status"] == "UNDEFINED" and f["negative_control"]["seeds"] == len(seed_shifts)
    assert f["positive_control"]["status"] == "ORDER_OK_NOISE_UNDEFINED" and f["positive_control"]["snr"] is None
    assert f["verdict"]["decision"] == "NOT_EVALUABLE"


# ---- floor check (accuracy form) ---------------------------------------------------------------------------------

def _rows(correct, n_choices=4, margin=False):
    out = {}
    for i, c in enumerate(correct):
        r = {"id": f"x{i}", "correct": int(c)}
        if margin:
            r["margin"] = 0.1
        else:
            r["n_choices"] = n_choices
        out[r["id"]] = r
    return out


def test_floor_check_at_chance_and_boundaries():
    n = 600
    se = math.sqrt(0.25 * 0.75 / n)
    at = C.floor_check([("m", _rows([1] * 150 + [0] * 450))], None)
    assert at["status"] == "FLOOR" and at["chance"] == 0.25 and abs(at["z_above_chance"]) < 1e-9
    below = C.floor_check([("m", _rows([1] * 100 + [0] * 500))], None)
    assert below["status"] == "FLOOR" and below["z_above_chance"] < 0
    # 162/600 = 0.27 is 1.13 null SE above chance: still floor; 180/600 = 0.30 is 2.83 SE: pass
    near = C.floor_check([("m", _rows([1] * 162 + [0] * 438))], None)
    assert near["status"] == "FLOOR" and math.isclose(near["z_above_chance"], 0.02 / se, rel_tol=1e-9)
    above = C.floor_check([("m", _rows([1] * 180 + [0] * 420))], None)
    assert above["status"] == "PASS" and above["z_above_chance"] >= C.FLOOR_SE


def test_floor_check_uses_the_strongest_checkpoint():
    weak, strong = _rows([1] * 150 + [0] * 450), _rows([1] * 300 + [0] * 300)
    r = C.floor_check([("weak", weak), ("strong", strong), ("weak2", weak)], None)
    assert r["strongest"] == "strong" and r["acc"] == 0.5 and r["status"] == "PASS"


def test_floor_check_chance_sources():
    rows = _rows([1] * 330 + [0] * 270, n_choices=2)       # chance 1/2 from n_choices, 0.55 accuracy: 2.45 SE
    assert C.floor_check([("m", rows)], None)["chance"] == 0.5
    assert C.floor_check([("m", rows)], None)["status"] == "PASS"
    assert C.floor_check([("m", rows)], 0.54)["status"] == "FLOOR"        # spec override beats n_choices
    pair = _rows([1] * 330 + [0] * 270, margin=True)                      # BLiMP style pair scorer: chance 0.5
    assert C.floor_check([("m", pair)], None)["chance"] == 0.5
    mixed = {f"x{i}": {"id": f"x{i}", "correct": 1, "n_choices": 2 + (i % 3)} for i in range(300)}  # per-item chance mean
    assert math.isclose(C.floor_check([("m", mixed)], None)["chance"], np.mean([1 / (2 + (i % 3)) for i in range(300)]))
    unknown = {f"x{i}": {"id": f"x{i}", "correct": i % 2} for i in range(100)}
    assert C.floor_check([("m", unknown)], None)["status"] == "UNDEFINED"


def test_accuracy_form_floor_end_to_end(tmp_path):
    # every checkpoint scores exactly chance: accuracy is FLOOR and only bits per byte is kept (and may still enter)
    spec = _spec(tmp_path, GOOD_LADDER, SEEDS_4, acc_ladder=[0.25] * 3, acc_seeds=[0.25] * 4)
    rep = C.calibrate(spec, reps=REPS)
    acc = rep["evals"]["set"]["forms"]["acc"]
    assert acc["floor_check"]["status"] == "FLOOR"
    assert acc["verdict"]["decision"] == "FLOOR_USE_BPB_ONLY"
    assert _bpb(rep)["verdict"]["decision"] == "ENTERS_DECISION_SET"
    assert rep["decision_set"] == ["set:bpb"] and "set:acc" in rep["dropped"]


def test_accuracy_form_passes_all_three(tmp_path):
    spec = _spec(tmp_path, GOOD_LADDER, SEEDS_4, acc_ladder=[0.40, 0.55, 0.70], acc_seeds=[0.69, 0.70, 0.71, 0.70])
    rep = C.calibrate(spec, reps=2000)
    acc = rep["evals"]["set"]["forms"]["acc"]
    assert acc["lower_is_better"] is False
    assert acc["floor_check"]["status"] == "PASS" and acc["positive_control"]["status"] == "PASS"
    assert acc["negative_control"]["status"] == "PASS"
    assert acc["verdict"]["decision"] == "ENTERS_DECISION_SET"
    assert sorted(rep["decision_set"]) == ["set:acc", "set:bpb"]


def test_accuracy_form_not_evaluable_without_chance_level(tmp_path):
    spec = _spec(tmp_path, GOOD_LADDER, SEEDS_4, acc_ladder=[0.40, 0.55, 0.70], acc_seeds=[0.69, 0.70, 0.71, 0.70])
    for e in spec["ladder"] + spec["seeds"]:  # strip n_choices from the dumps: chance is then unknown
        p = Path(e["items"]["set"])
        lines = p.read_text().splitlines()
        rows = [json.loads(l) for l in lines[1:]]
        for r in rows:
            r.pop("n_choices")
        N.write_items(p, json.loads(lines[0])["_header"], rows)
    acc = C.calibrate(spec, reps=2000)["evals"]["set"]["forms"]["acc"]
    assert acc["floor_check"]["status"] == "UNDEFINED" and acc["verdict"]["decision"] == "NOT_EVALUABLE"
    spec["chance"] = {"set": 0.25}  # the spec can supply it
    acc = C.calibrate(spec, reps=2000)["evals"]["set"]["forms"]["acc"]
    assert acc["floor_check"]["status"] == "PASS" and acc["verdict"]["decision"] == "ENTERS_DECISION_SET"


# ---- views, labels, inputs ---------------------------------------------------------------------------------------

def test_view_filter_keeps_the_locked_view_closed(tmp_path):
    # calibration rows have a clean ordered ladder; locked rows are reversed (later checkpoints worse) and would break it
    views = ["calibration" if i % 5 == 0 else "locked" for i in range(N_ITEMS)]
    rng = np.random.default_rng(3)
    base = rng.normal(3.0, 0.6, N_ITEMS)
    spec = {"ladder": [], "seeds": []}
    for kind, lst in (("L", "ladder"), ("S", "seeds")):
        for i in range(3 if kind == "L" else 4):
            cal_shift = GOOD_LADDER[i] if kind == "L" else -0.8
            lock_shift = -GOOD_LADDER[i] if kind == "L" else 0.8
            rows = []
            for j in range(N_ITEMS):
                sh = cal_shift if views[j] == "calibration" else lock_shift
                rows.append({"id": f"set/{j:04d}", "source": "s", "category": "s", "view": views[j], "span_bytes": BYTES,
                             "span_tokens": 3, "span_nll": float(base[j] + sh + rng.normal(0, 0.05))})
            p = tmp_path / f"{kind}{i}.jsonl"
            N.write_items(p, {"set": "set", "set_sha256": "synthetic"}, rows)
            e = {"label": f"{kind}{i}", "items": {"set": str(p)}}
            if kind == "L":
                e["tokens"] = 10 ** (i + 3)
            spec[lst].append(e)
    rep = C.calibrate(spec, view="calibration", reps=REPS)
    assert rep["view"] == "calibration" and rep["evals"]["set"]["items"] == N_ITEMS // 5
    assert _bpb(rep)["verdict"]["decision"] == "ENTERS_DECISION_SET"
    # the default view is the calibration one
    assert C.calibrate(spec, reps=REPS)["view"] == "calibration"
    locked = C.calibrate(spec, view="locked", reps=REPS)
    assert locked["evals"]["set"]["items"] == N_ITEMS - N_ITEMS // 5
    assert _bpb(locked)["positive_control"]["status"] == "FAIL"
    both = C.calibrate(spec, view="all", reps=REPS)
    assert both["evals"]["set"]["items"] == N_ITEMS


def test_rows_without_a_view_field_are_kept(tmp_path):
    rep = C.calibrate(_spec(tmp_path, GOOD_LADDER, SEEDS_4), view="calibration", reps=REPS)
    assert rep["evals"]["set"]["items"] == N_ITEMS


def test_empty_view_raises(tmp_path):
    spec = _spec(tmp_path, GOOD_LADDER, SEEDS_4, views=["locked"] * N_ITEMS)
    with pytest.raises(ValueError, match="no rows in view"):
        C.calibrate(spec, view="calibration", reps=REPS)


def test_input_errors(tmp_path):
    good = _spec(tmp_path, GOOD_LADDER, SEEDS_4)
    dup = {"ladder": good["ladder"], "seeds": [dict(good["seeds"][0], label="L0")] + good["seeds"][1:]}
    with pytest.raises(ValueError, match="labels must be unique"):
        C.calibrate(dup, reps=REPS)
    with pytest.raises(ValueError, match="at least 2 checkpoints"):
        C.calibrate({"ladder": good["ladder"][:1], "seeds": good["seeds"]}, reps=REPS)
    for toks in ([1000, 1000, 100000], [100000, 1000, 10]):
        ladder = [dict(e, tokens=t) for e, t in zip(good["ladder"], toks)]
        with pytest.raises(ValueError, match="strictly increasing"):
            C.calibrate({"ladder": ladder, "seeds": good["seeds"]}, reps=REPS)


def test_mismatched_sets_are_refused(tmp_path):
    spec = _spec(tmp_path, GOOD_LADDER, SEEDS_4)
    p = Path(spec["seeds"][0]["items"]["set"])
    lines = p.read_text().splitlines()
    N.write_items(p, dict(json.loads(lines[0])["_header"], set_sha256="a-different-frozen-set"),
                  [json.loads(l) for l in lines[1:]])
    with pytest.raises(ValueError, match="identical frozen set"):
        C.calibrate(spec, reps=REPS)


def test_ladder_is_ordered_by_tokens_not_by_list_position_labels(tmp_path):
    # tokens, not labels, define the order the controls assume: a spec whose list is tokens-increasing and improving passes
    rep = C.calibrate(_spec(tmp_path, GOOD_LADDER, SEEDS_4, tokens=[5, 50, 500]), reps=REPS)
    assert [l["tokens"] for l in rep["ladder"]] == [5, 50, 500]
    assert _bpb(rep)["positive_control"]["spearman_vs_tokens"] == pytest.approx(1.0)


def test_render_lists_every_eval_form_and_the_decision_set(tmp_path):
    rep = C.calibrate(_spec(tmp_path, GOOD_LADDER, SEEDS_4, acc_ladder=[0.25] * 3, acc_seeds=[0.25] * 4), reps=REPS)
    text = C.render(rep)
    assert "set:bpb" in text and "set:acc" in text and "FLOOR_USE_BPB_ONLY" in text and "decision set: set:bpb" in text


# ---- end to end on the CPU toy checkpoint ladder -----------------------------------------------------------------

def test_toy_dry_run_robust_properties(tmp_path):
    # about 20 s on 2 threads. Observed margins: csqa accuracy 1.5 null SE above chance (limit 2.0), arc_easy bits per
    # byte 4.98 -> 1.99 -> 0.28 -> 0.004 down the ladder; the thread count is pinned because float sums move with it
    prev = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        rep = D.run(tmp_path / "dry", n_items=1200, steps=(60, 180, 480), n_seeds=3, reps=300)
    finally:
        torch.set_num_threads(prev)
    json.dumps(rep)
    assert rep["toy"]["seconds"] < 60
    # unlearnable questions: accuracy is at chance by construction -> FLOOR, bits per byte is kept for the ladder check
    assert rep["evals"]["csqa"]["forms"]["acc"]["floor_check"]["status"] == "FLOOR"
    assert rep["evals"]["csqa"]["forms"]["acc"]["verdict"]["decision"] == "FLOOR_USE_BPB_ONLY"
    # learnable facts: the gold-answer bits per byte falls along the ladder (untrained -> 60 -> 180 -> 480 steps)
    vals = rep["evals"]["arc_easy"]["forms"]["bpb"]["values"]
    ladder = [vals[l["label"]] for l in rep["ladder"]]
    assert all(b < a for a, b in zip(ladder[:-1], ladder[1:])), ladder
    assert (tmp_path / "dry" / "spec.json").exists() and (tmp_path / "dry" / "report.json").exists()
    assert set(rep["evals"]) == {"arc_easy", "csqa"}
