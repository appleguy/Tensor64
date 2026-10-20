#!/usr/bin/env python3
"""Grade the matched 8K/12K/16K tokenizer comparison against its pre-registered rule.

Inputs per arm: a bpb_rescore_v1 JSON and an MC600 factual_likelihood_v1 .items.json
(scored with --normalization-unit bytes so choice scores compare across vocabularies).
The seed-noise floor is given in nats/token and converted to bits/byte per view with
the control arm's bytes/token (the largest floor, so the rule is conservative). Measured
seed pairs (--seed-pair NAME=A_BPB_JSON,B_BPB_JSON: same recipe and data, different seed)
add a per-view spread |bpb(A)-bpb(B)|; the per-view spread used is the LARGEST of the
borrowed one and every measured pair (ledger amendment 20261020, before any arm trained).

Rule, d_k = bpb(control) - bpb(Tk), f = 2 x seed spread in bpb:
  ADOPT-SIGNAL: d_k > f on BOTH the pooled val view and the G1 view AND the MC600 chat
                norm paired diff (Tk - control) CI is not entirely below 0.
  REJECT:       d_k < -f on either view, OR the MC600 CI is entirely below 0 while d_k
                is not above f on both views.
  INCONCLUSIVE: otherwise (a d_k > f on both views with the MC CI entirely below 0 is
                reported as a quality/MC conflict).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiments.t64_quality.mc600_paired_v1 import compare

LN2 = math.log(2.0)
FAMILIES = ("general", "simplewiki", "facts")


def pooled_val(result: dict) -> dict:
    fams = result["results"]["val_rescore"]
    nll = sum(fams[f]["nll_nats"] for f in FAMILIES)
    nbytes = sum(fams[f]["target_utf8_bytes"] for f in FAMILIES)
    tokens = sum(fams[f]["target_tokens"] for f in FAMILIES)
    return {"bpb": nll / nbytes / LN2, "bytes": nbytes, "tokens": tokens,
            "bytes_per_token": nbytes / tokens}


def arm_row(bpb_json: dict) -> dict:
    g1 = bpb_json["results"]["g1_val"]
    row = {"tokenizer_sha256": bpb_json["tokenizer_sha256"],
           "checkpoint_sha256": bpb_json["checkpoint_sha256"],
           "vocab": bpb_json["tokenizer_vocab_size"],
           "val": pooled_val(bpb_json),
           "val_by_family": {f: bpb_json["results"]["val_rescore"][f]["bits_per_byte"] for f in FAMILIES},
           "g1": {"bpb": g1["bits_per_byte"], "bytes": g1["target_utf8_bytes"],
                  "tokens": g1["target_tokens"], "bytes_per_token": g1["bytes_per_target_token"]}}
    return row


def floor_bpb(spread_nats_per_token: float, bytes_per_token: float) -> float:
    """Two times the seed spread, converted from nats/token to bits/byte."""
    return 2.0 * spread_nats_per_token / bytes_per_token / LN2


def verdict(d_val: float, d_g1: float, f_val: float, f_g1: float, mc_ci: list[float]) -> tuple[str, str]:
    above = d_val > f_val and d_g1 > f_g1
    mc_ok = mc_ci[1] >= 0.0
    if d_val < -f_val or d_g1 < -f_g1:
        return "REJECT", "bpb worse than the seed-noise floor on a primary view"
    if above and mc_ok:
        return "ADOPT-SIGNAL", "bpb better than the floor on both views and MC600 not worse"
    if mc_ci[1] < 0.0 and not above:
        return "REJECT", "MC600 CI entirely below 0 and bpb not clearly better"
    if above and not mc_ok:
        return "INCONCLUSIVE", "quality/MC conflict: bpb better on both views but MC600 CI entirely below 0"
    return "INCONCLUSIVE", "differences inside the seed-noise floor"


def seed_pair_spreads(seed_pairs: dict[str, tuple[dict, dict]]) -> dict[str, dict]:
    """Per-view |bpb difference| of each measured same-recipe seed pair."""
    out = {}
    for name, (a, b) in seed_pairs.items():
        ra, rb = arm_row(a), arm_row(b)
        out[name] = {v: abs(ra[v]["bpb"] - rb[v]["bpb"]) for v in ("val", "g1")}
    return out


def grade(control: str, arms: dict[str, dict], spread_nats_per_token: float,
          reps: int = 4000, seed: int = 0, seed_pairs: dict[str, tuple[dict, dict]] | None = None) -> dict:
    ctl = arm_row(arms[control]["bpb"])
    pair_spreads = seed_pair_spreads(seed_pairs or {})
    floors, basis, spreads = {}, {}, {}
    for view in ("val", "g1"):
        borrowed = spread_nats_per_token / ctl[view]["bytes_per_token"] / LN2
        cands = {"borrowed": borrowed, **{n: s[view] for n, s in pair_spreads.items()}}
        basis[view] = max(cands, key=cands.get)
        spreads[view] = cands[basis[view]]
        floors[view] = 2.0 * spreads[view]
    f_val, f_g1 = floors["val"], floors["g1"]
    out = {"control": control, "seed_spread_nats_per_token": spread_nats_per_token,
           "seed_pair_spreads_bpb": pair_spreads, "spread_bpb": spreads, "floor_basis": basis,
           "floor_bpb_val": f_val, "floor_bpb_g1": f_g1, "arms": {}, "verdicts": {}}
    ctl_items = arms[control]["mc_items"]
    for name, data in arms.items():
        row = arm_row(data["bpb"])
        if name != control:
            row["d_val"] = ctl["val"]["bpb"] - row["val"]["bpb"]
            row["d_g1"] = ctl["g1"]["bpb"] - row["g1"]["bpb"]
            row["bytes_per_token_gain_val"] = row["val"]["bytes_per_token"] / ctl["val"]["bytes_per_token"] - 1
            mc = {style: compare(ctl_items[style], data["mc_items"][style], "norm", reps, seed)
                  for style in ("chat", "plain")}
            row["mc600_vs_control"] = mc
            out["verdicts"][name] = verdict(row["d_val"], row["d_g1"], f_val, f_g1, mc["chat"]["ci95"])
        out["arms"][name] = row
    return out


def markdown(report: dict) -> str:
    pairs = "; ".join(f"{n}: val {s['val']:.4f}, G1 {s['g1']:.4f}" for n, s in report["seed_pair_spreads_bpb"].items())
    lines = [f"Seed floor: borrowed {report['seed_spread_nats_per_token']:.4f} nats/token spread"
             + (f", measured seed pairs |d bpb| ({pairs})" if pairs else "") + f" -> "
             f"f(val)={report['floor_bpb_val']:.4f} [{report['floor_basis']['val']}], "
             f"f(G1)={report['floor_bpb_g1']:.4f} [{report['floor_basis']['g1']}] bits/byte (2x largest spread).", "",
             "| arm | vocab | val bpb | G1 bpb | val B/tok | d_val | d_G1 | MC600 chat diff [95% CI] | verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, row in report["arms"].items():
        if name == report["control"]:
            lines.append(f"| {name} (control) | {row['vocab']} | {row['val']['bpb']:.4f} | {row['g1']['bpb']:.4f} | "
                         f"{row['val']['bytes_per_token']:.3f} | - | - | - | - |")
            continue
        mc = row["mc600_vs_control"]["chat"]
        v, why = report["verdicts"][name]
        lines.append(f"| {name} | {row['vocab']} | {row['val']['bpb']:.4f} | {row['g1']['bpb']:.4f} | "
                     f"{row['val']['bytes_per_token']:.3f} | {row['d_val']:+.4f} | {row['d_g1']:+.4f} | "
                     f"{mc['diff']:+.3f} [{mc['ci95'][0]:+.3f}, {mc['ci95'][1]:+.3f}] | {v}: {why} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--control", default="T08")
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=BPB_JSON,MC_ITEMS_JSON")
    ap.add_argument("--seed-spread-nats-per-token", type=float, required=True)
    ap.add_argument("--seed-pair", action="append", default=[], metavar="NAME=A_BPB_JSON,B_BPB_JSON",
                    help="measured same-recipe seed pair (bpb_rescore_v1 JSONs); repeatable")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    arms = {}
    for spec in args.arm:
        name, paths = spec.split("=", 1)
        bpb_path, mc_path = paths.split(",", 1)
        arms[name] = {"bpb": json.loads(Path(bpb_path).read_text(encoding="utf-8")),
                      "mc_items": json.loads(Path(mc_path).read_text(encoding="utf-8"))}
    if args.control not in arms:
        raise SystemExit("control arm missing")
    seed_pairs = {}
    for spec in args.seed_pair:
        name, paths = spec.split("=", 1)
        a, b = paths.split(",", 1)
        seed_pairs[name] = (json.loads(Path(a).read_text(encoding="utf-8")),
                            json.loads(Path(b).read_text(encoding="utf-8")))
    report = grade(args.control, arms, args.seed_spread_nats_per_token, seed_pairs=seed_pairs)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))


if __name__ == "__main__":
    main()
