"""Compare paired, sealed D640 trained receipts without GPU access."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re

PIN = Path(__file__).with_name("eval_bpb_panel_abi_v2.json")
PANELS = {"fixed95": 95, "panel391": 391}
SHA = re.compile("[a-f0-9]{64}")
BOOTSTRAP_DRAWS = 4096


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load_arm(receipt, checkpoint_sha, pins):
    require(receipt["evaluation_kind"] == "trained" and SHA.fullmatch(checkpoint_sha)
            and receipt["checkpoint_sha256"] == checkpoint_sha, "missing trained checkpoint pin")
    arm = [v for v, pin in pins.items() if pin["tokenizer_sha256"] == receipt["tokenizer_sha256"]]
    require(len(arm) == 1, "tokenizer is not a pinned arm")
    pin = pins[arm[0]]
    for key in ("scoring_abi", "gen_max", "context", "panel_sha256"):
        require(receipt[key] == pin[key], f"unmatched sealed scoring ABI: {key}")
    panels = {k: {} for k in PANELS}
    for row in receipt["rows"]:
        panel, key, nb, nll, clean = (row[k] for k in ("panel", "row", "bytes", "ans_nll_sum", "clean_end"))
        require(panel in PANELS and re.fullmatch(re.escape(panel) + ":[1-9][0-9]*", key)
                and key not in panels[panel], "invalid or duplicate row identity")
        require(type(nb) is int and nb > 0 and type(nll) in (int, float)
                and math.isfinite(nll) and nll >= 0 and type(clean) is bool,
                "invalid answer bytes, NLL, or clean-ending flag")
        panels[panel][key] = (nb, nll, clean)
    require({p: len(table) for p, table in panels.items()} == PANELS,
            "sealed panel incomplete")
    require(sum(v[0] for p in panels.values() for v in p.values()) == pin["answer_bytes"],
            "sealed answer byte total differs from preflight")
    manifest = sorted([key, panel, val[0]]
                      for panel, table in panels.items() for key, val in table.items())
    digest = hashlib.sha256(json.dumps(manifest, separators=(",", ":")).encode()).hexdigest()
    require(digest == pin["row_byte_manifest_sha256"], "sealed row/byte identity differs from preflight")
    return arm[0], panels


def metrics(rows):
    nb = sum(r[0] for r in rows)
    nll_base, nll_cand = (math.fsum(r[i] for r in rows) for i in (1, 2))
    require(nll_base > 0, "baseline NLL is zero: undefined relative BPB")
    ending_pp = 100 * sum(r[4] - r[3] for r in rows) / len(rows)
    return dict(rows=len(rows), answer_bytes=nb,
                baseline_bpb=nll_base / (nb * math.log(2)), candidate_bpb=nll_cand / (nb * math.log(2)),
                candidate_bpb_improvement_pct=100 * (nll_base - nll_cand) / nll_base,
                candidate_clean_ending_delta_pp=ending_pp)


def bootstrap(panels, draws):
    rng = random.Random(640)
    bpbs, ends = [], []
    for _ in range(draws):
        scores = metrics([rows[rng.randrange(len(rows))] for rows in panels for _ in rows])
        bpbs.append(scores["candidate_bpb_improvement_pct"])
        ends.append(scores["candidate_clean_ending_delta_pp"])
    def interval(values):
        values.sort()
        last = len(values) - 1
        return [values[math.floor(last * .025)], values[math.ceil(last * .975)]]
    return dict(draws=draws, seed=640, paired_item_bpb_improvement_pct=interval(bpbs),
                paired_item_clean_ending_delta_pp=interval(ends))


def compare(baseline, candidate, baseline_sha, candidate_sha, pins, *, draws=BOOTSTRAP_DRAWS):
    require(type(draws) is int and draws > 0, "positive bootstrap draw count required")
    require(baseline_sha != candidate_sha, "identical checkpoint cannot be a treatment")
    b_size, b = load_arm(baseline, baseline_sha, pins)
    c_size, c = load_arm(candidate, candidate_sha, pins)
    paired = {}
    for p in PANELS:
        require(b[p].keys() == c[p].keys(), "row identities differ between arms")
        paired[p] = []
        for key in sorted(b[p]):
            nb, annl, aclean = b[p][key]
            cb, cnnl, cclean = c[p][key]
            require(nb == cb, f"answer bytes differ at {key}")
            paired[p].append((nb, annl, cnnl, aclean, cclean))
    pooled = metrics([r for p in paired.values() for r in p])
    return dict(scope="paired fixed-panel trained predictions; no checkpoint selection or approval",
                orientation="positive improvements favor candidate",
                baseline={"vocab": b_size, "checkpoint_sha256": baseline_sha},
                candidate={"vocab": c_size, "checkpoint_sha256": candidate_sha},
                pooled=pooled, panels={p: metrics(r) for p, r in paired.items()},
                uncertainty=bootstrap(list(paired.values()), draws),
                uncertainty_scope="stratified paired item resampling, not training seed or corpus uncertainty")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate"):
        ap.add_argument("--" + name, required=True, type=Path)
        ap.add_argument("--" + name + "-checkpoint-sha", required=True)
    a = ap.parse_args()
    a_raw, b_raw = a.baseline.read_bytes(), a.candidate.read_bytes()
    report = compare(json.loads(a_raw), json.loads(b_raw), a.baseline_checkpoint_sha,
                     a.candidate_checkpoint_sha, json.loads(PIN.read_text())["arms"])
    report["receipt_sha256"] = dict(baseline=hashlib.sha256(a_raw).hexdigest(),
                                    candidate=hashlib.sha256(b_raw).hexdigest())
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
