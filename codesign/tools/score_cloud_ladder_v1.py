#!/usr/bin/env python3
"""Pre-registered scorer for the cloud capacity ladder (t64-codesign, 2026-10-20).

Source of the rules:
  docs/research_notes/2026-10-20_cloud_capacity_ladder_specs_v1.md section (4)
  and task docs/research_notes/2026-10-20_task_cloud_ladder_scorer_v1.md (836974f; zd 20261020-182825-d24f);
  review fixes by t64-codesign (exact-boundary LIFT_EPS, restart segments, fallback withheld) before any result.

This scorer is frozen before any arm's results land. All lift rules, gates,
and noise floor thresholds are fixed in Git first.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Frozen Constants (per 2026-10-20_cloud_capacity_ladder_specs_v1.md section 4
# and task 20261020-182825-d24f)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = Path("/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_ladder/results")
DEFAULT_SPEC = REPO_ROOT / "experiments/cloud_probe/capacity_ladder_v1.json"

TRAIN_LOSS_TAIL_STEPS = 500  # train_tail is mean loss over records with step > final - 500
TRAIN_LOSS_DELTA_THRESHOLD = 0.30  # train_tail(arm) - X0_tail > 0.30 -> INVALID; ahead by >0.30 -> WARN
MOE_STEP_FRAC = 0.8  # MoE routing checks over records with step >= 0.8 * final
MOE_ENTROPY_MIN = 0.50  # mean moe_entropy_mean >= 0.50
MOE_OVERFLOW_MAX = 0.25  # mean moe_overflow_mean <= 0.25
FLOOR_MIN_NAT = 0.0057  # floor f = max(2 * s, 0.0057) nats/token
FLOOR_S_MULT = 2.0
# Review fix: logged NLLs have 4 decimals, so a delta exactly at -f must LIFT; a bare float compare
# scored 605 of the probed exact-boundary 4-dp cases NO LIFT. Real differences are >= 1e-4, far above this.
LIFT_EPS = 1e-9
VAL_TOKENS_PER_EVAL = 8192 * 256  # 2,097,152 tokens

FALLBACK_RECOMMENDATION = "keep the L255 scale; spend on data / teacher"

# N64 physical / simulator references for candidate arms (extra ms vs control)
N64_COSTS: Dict[str, Dict[str, Any]] = {
    "C1_engram12x": {
        "extra_ms": 9.73,
        "label": "+9.73 ms (MEASURED-PHYS ROM A, 440.05 vs ctrl 430.32)",
    },
    "C2_moe32x512": {
        "extra_ms": 34.7,
        "label": "+34.7 ms (MEASURED-PHYS v2.3, 466.8 vs 432.1)",
    },
    "C3_pingpong2x2": {
        "extra_ms": 128.72,
        "label": "+128.72 ms (SIM Pareto v3 ring_cr 568.2 vs SIM ctrl 439.48; MEASURED-PHYS without ring +404.1)",
    },
    "C4_ffn1344": {
        "extra_ms": 65.12,
        "label": "+65.12 ms (MEASURED-PHYS ROM A, 495.44 vs 430.32)",
    },
}


def parse_argv_int(argv: List[str], key: str, default: int = 0) -> int:
    """Extract integer flag from command line argv list."""
    if key in argv:
        idx = argv.index(key)
        if idx + 1 < len(argv):
            try:
                return int(argv[idx + 1])
            except ValueError:
                pass
    return default


def parse_argv_str(argv: List[str], key: str, default: str = "") -> str:
    """Extract string flag from command line argv list."""
    if key in argv:
        idx = argv.index(key)
        if idx + 1 < len(argv):
            return argv[idx + 1]
    return default


def load_spec_arms(spec_path: Path) -> List[Dict[str, Any]]:
    """Load arm metadata from ladder specification JSON."""
    if not spec_path.is_file():
        raise FileNotFoundError(f"Spec file not found: {spec_path}")
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    arms = []
    for entry in data.get("arms", []):
        name = entry["name"]
        argv = entry.get("argv", [])
        steps = parse_argv_int(argv, "--steps", 4959)
        batch_size = parse_argv_int(argv, "--batch-size", 64)
        grad_accum = parse_argv_int(argv, "--grad-accum", 8)
        seq_len = parse_argv_int(argv, "--seq-len", 256)
        expected_tokens = steps * batch_size * grad_accum * seq_len
        arch_json = parse_argv_str(argv, "--arch", "")
        arch_dict = {}
        if arch_json:
            try:
                arch_dict = json.loads(arch_json)
            except Exception:
                pass
        moe_dispatch = parse_argv_str(argv, "--moe-dispatch", "")
        is_moe = bool(arch_dict.get("use_moe"))
        arms.append({
            "name": name,
            "description": entry.get("description", ""),
            "steps": steps,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "seq_len": seq_len,
            "expected_tokens": expected_tokens,
            "is_moe": is_moe,
            "moe_dispatch": moe_dispatch,
            "raw_entry": entry,
        })
    return arms


def parse_progress_file(path: Path, arm_meta: Dict[str, Any], run_meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Parse progress.jsonl for one arm and evaluate arm-local gates."""
    steps = arm_meta["steps"]
    expected_tokens = arm_meta["expected_tokens"]
    is_moe = arm_meta["is_moe"]
    if run_meta and run_meta.get("arch_config", {}).get("use_moe"):
        is_moe = True

    def invalid(reason: str) -> Dict[str, Any]:
        return {"status": "INVALID", "invalid_reason": reason, "records": [], "val_records": {},
                "restart_segments_discarded": 0}

    all_records: List[Dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    return invalid(f"malformed line {line_no}")
                if not isinstance(rec, dict) or not isinstance(rec.get("step"), int):
                    return invalid(f"malformed line {line_no}")
                all_records.append(rec)
    except Exception as e:
        return invalid(f"read error: {e}")

    # Restart segments (review fix, t64-codesign 2026-10-20, before any result landed): the trainer opens
    # progress.jsonl in append mode, so a rerun in the same save dir appends a second run from step 1.
    # A step that does not increase starts a new segment; only the last segment is the scored run, and the
    # number of discarded segments is reported.
    seg_starts = [0] + [i for i in range(1, len(all_records))
                        if all_records[i]["step"] <= all_records[i - 1]["step"]]
    records = all_records[seg_starts[-1]:]
    restarts = len(seg_starts) - 1

    val_records: Dict[int, float] = {}
    moe_telemetry_found = False
    for rec in records:
        # Gate 2: Finite gate for loss, grad_norm, val_nll_*
        for key, val in rec.items():
            if key in ("loss", "grad_norm") or key.startswith("val_nll"):
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                    out = invalid("non-finite")
                    out["restart_segments_discarded"] = restarts
                    return out
        if "val_nll_fineweb" in rec:
            val_records[rec["step"]] = float(rec["val_nll_fineweb"])
        if "moe_entropy_mean" in rec:
            moe_telemetry_found = True
            is_moe = True

    # Gate 1 & Completeness: final record with val_nll_fineweb at final step
    if steps not in val_records:
        return {
            "restart_segments_discarded": restarts,
            "status": "INCOMPLETE",
            "invalid_reason": None,
            "records": records,
            "val_records": val_records,
            "is_moe": is_moe,
        }

    # Verify final token count
    final_recs = [r for r in records if r.get("step") == steps]
    final_tokens_seen = final_recs[-1].get("tokens_seen") if final_recs else None
    if final_tokens_seen != expected_tokens:
        return {
            "restart_segments_discarded": restarts,
            "status": "INVALID",
            "invalid_reason": "token count",
            "records": records,
            "val_records": val_records,
            "is_moe": is_moe,
        }

    # Gate 4: MoE routing gate
    moe_stats: Dict[str, Any] = {}
    if is_moe:
        if not moe_telemetry_found:
            return {
                "restart_segments_discarded": restarts,
                "status": "INVALID",
                "invalid_reason": "MoE telemetry missing",
                "records": records,
                "val_records": val_records,
                "is_moe": True,
            }
        tail_step_min = MOE_STEP_FRAC * steps
        moe_recs = [r for r in records if r.get("step", 0) >= tail_step_min and "moe_entropy_mean" in r]
        if not moe_recs:
            return {
                "restart_segments_discarded": restarts,
                "status": "INVALID",
                "invalid_reason": "MoE telemetry missing",
                "records": records,
                "val_records": val_records,
                "is_moe": True,
            }
        ent_means = [r["moe_entropy_mean"] for r in moe_recs]
        ent_mins = [r.get("moe_entropy_min", r["moe_entropy_mean"]) for r in moe_recs]
        over_means = [r.get("moe_overflow_mean", 0.0) for r in moe_recs]
        consec_means = [r.get("moe_consec_reuse", 0.0) for r in moe_recs]

        mean_ent = sum(ent_means) / len(ent_means)
        min_ent = min(ent_mins)
        mean_over = sum(over_means) / len(over_means)
        mean_consec = sum(consec_means) / len(consec_means)

        dispatch_mode = (run_meta.get("args", {}).get("moe_dispatch")
                         if run_meta else arm_meta.get("moe_dispatch") or "unknown")

        moe_stats = {
            "entropy_mean": mean_ent,
            "entropy_min": min_ent,
            "overflow_mean": mean_over,
            "consec_reuse_mean": mean_consec,
            "moe_dispatch": dispatch_mode,
        }

        if mean_ent < MOE_ENTROPY_MIN or mean_over > MOE_OVERFLOW_MAX:
            return {
                "restart_segments_discarded": restarts,
                "status": "INVALID",
                "invalid_reason": "routing collapsed",
                "records": records,
                "val_records": val_records,
                "is_moe": True,
                "moe_stats": moe_stats,
            }

    # Calculate train tail loss (step > steps - TRAIN_LOSS_TAIL_STEPS)
    tail_recs = [r for r in records if r.get("step", 0) > steps - TRAIN_LOSS_TAIL_STEPS and "loss" in r]
    train_tail = (sum(r["loss"] for r in tail_recs) / len(tail_recs)) if tail_recs else None

    return {
        "restart_segments_discarded": restarts,
        "status": "VALID",
        "invalid_reason": None,
        "records": records,
        "val_records": val_records,
        "train_tail": train_tail,
        "is_moe": is_moe,
        "moe_stats": moe_stats,
    }


def score_ladder(root: Path, spec_path: Path, val_bytes: Optional[int] = None) -> Dict[str, Any]:
    """Score the cloud capacity ladder across all arms."""
    arms = load_spec_arms(spec_path)
    arm_results: Dict[str, Dict[str, Any]] = {}

    for arm in arms:
        name = arm["name"]
        arm_dir = root / name
        prog_path = arm_dir / "progress.jsonl"
        meta_path = arm_dir / "run_meta.json"

        run_meta = None
        if meta_path.is_file():
            try:
                run_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        if not prog_path.is_file():
            arm_results[name] = {
                "name": name,
                "status": "MISSING",
                "invalid_reason": None,
                "arm_meta": arm,
                "run_meta": run_meta,
                "val_records": {},
            }
            continue

        res = parse_progress_file(prog_path, arm, run_meta)
        res["name"] = name
        res["arm_meta"] = arm
        res["run_meta"] = run_meta
        arm_results[name] = res

    # Gate 3: Train-loss gate against X0 controls
    ctrl_names = ("X0_ctrl_s1996", "X0_ctrl_s1997")
    ctrl_tails = []
    for cname in ctrl_names:
        c_res = arm_results.get(cname)
        if c_res and c_res.get("status") in ("VALID", "INCOMPLETE") and c_res.get("train_tail") is not None:
            ctrl_tails.append(c_res["train_tail"])

    x0_tail = (sum(ctrl_tails) / len(ctrl_tails)) if len(ctrl_tails) == 2 else None

    for name, res in arm_results.items():
        if name in ctrl_names or res["status"] != "VALID":
            continue
        train_tail = res.get("train_tail")
        if train_tail is not None and x0_tail is not None:
            diff = train_tail - x0_tail
            if diff > TRAIN_LOSS_DELTA_THRESHOLD:
                res["status"] = "INVALID"
                res["invalid_reason"] = f"train loss behind X0 by {diff:.4f}"
            elif -diff > TRAIN_LOSS_DELTA_THRESHOLD:
                res["warn"] = f"train loss ahead of X0 by {-diff:.4f}: memorisation check"

    # Gate 5: Noise floor calculation
    c96 = arm_results.get("X0_ctrl_s1996")
    c97 = arm_results.get("X0_ctrl_s1997")
    floor_available = (
        c96 is not None and c96.get("status") == "VALID" and
        c97 is not None and c97.get("status") == "VALID"
    )

    floor_data: Dict[str, Any] = {"available": floor_available}
    if floor_available:
        steps_96 = c96["arm_meta"]["steps"]
        steps_97 = c97["arm_meta"]["steps"]
        nll_96 = c96["val_records"][steps_96]
        nll_97 = c97["val_records"][steps_97]
        s = abs(nll_96 - nll_97)
        f = max(FLOOR_S_MULT * s, FLOOR_MIN_NAT)
        x0_mean = (nll_96 + nll_97) / 2.0
        floor_data.update({
            "nll_96": nll_96,
            "nll_97": nll_97,
            "s": s,
            "f": f,
            "x0_mean": x0_mean,
        })

    # Gate 6: Lift rule evaluation
    lifting_arms: List[Dict[str, Any]] = []
    val_points = sorted({step for res in arm_results.values() for step in res.get("val_records", {})})

    for name, res in arm_results.items():
        if name in ctrl_names:
            continue
        if res["status"] != "VALID":
            res["verdict"] = None
            continue
        if not floor_available:
            res["verdict"] = None
            continue

        final_step = res["arm_meta"]["steps"]
        nll_final = res["val_records"][final_step]
        delta = nll_final - floor_data["x0_mean"]
        lifts = (delta <= -floor_data["f"] + LIFT_EPS)
        verdict = "LIFT" if lifts else "NO LIFT"

        # Paired delta vs X0_ctrl_s1996 across all val steps
        paired_deltas: Dict[int, float] = {}
        for st, arm_nll in sorted(res["val_records"].items()):
            if st in c96["val_records"]:
                paired_deltas[st] = arm_nll - c96["val_records"][st]

        trend = None
        if len(paired_deltas) >= 2:
            st_first = min(paired_deltas)
            st_last = max(paired_deltas)
            trend = "gap grows" if paired_deltas[st_last] < paired_deltas[st_first] else "gap closes"

        res["delta"] = delta
        res["verdict"] = verdict
        res["paired_deltas"] = paired_deltas
        res["trend"] = trend

        if lifts:
            cost_info = N64_COSTS.get(name, {"extra_ms": 1.0, "label": "no extra ms"})
            extra_ms = cost_info["extra_ms"]
            gain_per_ms = (-delta) / max(extra_ms, 1.0)
            lifting_arms.append({
                "name": name,
                "delta": delta,
                "extra_ms": extra_ms,
                "cost_label": cost_info["label"],
                "gain_per_ms": gain_per_ms,
            })

    # Rank lifting arms by gain/ms descending
    lifting_arms.sort(key=lambda x: x["gain_per_ms"], reverse=True)

    # Bits per byte calculation
    bpb_info = None
    if val_bytes is not None and val_bytes > 0:
        bpb_factor = VAL_TOKENS_PER_EVAL / (math.log(2) * val_bytes)
        bpb_info = {
            "val_bytes": val_bytes,
            "val_tokens": VAL_TOKENS_PER_EVAL,
            "factor": bpb_factor,
        }
        for res in arm_results.values():
            if res.get("status") == "VALID":
                final_step = res["arm_meta"]["steps"]
                res["bpb"] = res["val_records"][final_step] * bpb_factor

    return {
        "root": str(root),
        "spec_path": str(spec_path),
        "arms": arm_results,
        "floor": floor_data,
        "lifting_arms": lifting_arms,
        "bpb_info": bpb_info,
        "val_points": val_points,
    }


def format_markdown_report(scored: Dict[str, Any]) -> str:
    """Format ladder scoring output into a clean Markdown report."""
    lines = []
    lines.append("# Cloud Capacity Ladder Score Report")
    lines.append(f"- **Results root:** `{scored['root']}`")
    lines.append(f"- **Spec:** `{scored['spec_path']}`")
    lines.append("")

    # Noise Floor Section
    lines.append("## (1) Noise Floor")
    fl = scored["floor"]
    if fl["available"]:
        lines.append(f"- **X0_ctrl_s1996 NLL:** `{fl['nll_96']:.4f}`")
        lines.append(f"- **X0_ctrl_s1997 NLL:** `{fl['nll_97']:.4f}`")
        lines.append(f"- **Seed spread s:** `|{fl['nll_96']:.4f} - {fl['nll_97']:.4f}| = {fl['s']:.4f}`")
        lines.append(f"- **Frozen floor threshold f:** `max(2s, 0.0057) = {fl['f']:.4f}` nats/token")
        lines.append(f"- **Control Mean NLL:** `{fl['x0_mean']:.4f}`")
    else:
        lines.append("**FLOOR UNAVAILABLE**: Both controls (X0_ctrl_s1996 and X0_ctrl_s1997) must be VALID to evaluate lift.")
    lines.append("")

    # Primary Results Table
    lines.append("## (2) Arm Results")
    lines.append("| Arm | Status | Final NLL | Delta vs X0 | Paired vs s1996 (1240 / 2480 / 3720 / 4959) | Trend | Verdict |")
    lines.append("|---|---|---:|---:|---|---|---|")

    for name, res in scored["arms"].items():
        status = res["status"]
        if status == "INVALID":
            status_str = f"INVALID ({res.get('invalid_reason')})"
        else:
            status_str = status
            if res.get("warn"):
                status_str += f" <br>*{res['warn']}*"
        if res.get("restart_segments_discarded"):
            status_str += f" <br>*RESTART: {res['restart_segments_discarded']} earlier segment(s) in progress.jsonl discarded; last run scored*"

        final_step = res["arm_meta"]["steps"]
        nll_str = f"{res['val_records'][final_step]:.4f}" if final_step in res.get("val_records", {}) else "-"
        delta_str = f"{res['delta']:+.4f}" if "delta" in res else "-"

        paired = res.get("paired_deltas", {})
        if paired:
            p_strs = [f"{paired.get(st, 0.0):+.4f}" if st in paired else "-" for st in (1240, 2480, 3720, 4959)]
            paired_str = " / ".join(p_strs)
        else:
            paired_str = "-"

        trend_str = res.get("trend") or "-"
        verdict_str = res.get("verdict") or "-"

        lines.append(f"| {name} | {status_str} | {nll_str} | {delta_str} | {paired_str} | {trend_str} | {verdict_str} |")
    lines.append("")

    # MoE Telemetry Section
    moe_arms = [res for res in scored["arms"].values() if res.get("is_moe") and res.get("moe_stats")]
    if moe_arms:
        lines.append("## (3) MoE Routing Telemetry")
        for res in moe_arms:
            st = res["moe_stats"]
            lines.append(f"### {res['name']}")
            lines.append(f"- **Dispatch mode:** `{st['moe_dispatch']}`")
            lines.append(f"- **Router entropy (tail mean / min):** `{st['entropy_mean']:.4f}` / `{st['entropy_min']:.4f}` (gate >= {MOE_ENTROPY_MIN})")
            lines.append(f"- **Router overflow (tail mean):** `{st['overflow_mean']:.4f}` (gate <= {MOE_OVERFLOW_MAX})")
            lines.append(f"- **Consecutive expert reuse (tail mean):** `{st['consec_reuse_mean']:.4f}`")
            lines.append("> *Note: A near-uniform router with the dense-gap symptom (entropy ~0.98, loss far above control) is caught by gate 3 (train-loss gate), because entropy alone is not diagnostic.*")
            lines.append("")

    # Bits per Byte Section (if requested)
    if scored.get("bpb_info"):
        bpb_info = scored["bpb_info"]
        lines.append("## (4) Bits Per Byte (bpb)")
        lines.append(f"- Formula: `bpb = (NLL / ln 2) * (val_tokens / val_bytes)`")
        lines.append(f"- Parameters: `val_tokens = {bpb_info['val_tokens']:,}`, `val_bytes = {bpb_info['val_bytes']:,}`, `factor = {bpb_info['factor']:.6f}`")
        for name, res in scored["arms"].items():
            if "bpb" in res:
                lines.append(f"- `{name}`: `{res['bpb']:.4f}` bpb")
        lines.append("")

    # N64 Reading & Verdict Ranking
    lines.append("## (5) N64 Physical Reading & Ranking")
    if not fl["available"]:
        lines.append("Verdicts withheld: noise floor is unavailable.")
    elif scored["lifting_arms"]:
        lines.append("Lifting candidates ranked by gain per N64 millisecond (`gain/ms = (-delta) / max(extra_ms, 1.0)`):")
        lines.append("")
        lines.append("| Rank | Arm | NLL Gain (-delta) | N64 Cost vs Control | Gain / ms |")
        lines.append("|---:|---|---:|---|---:|")
        for rank, item in enumerate(scored["lifting_arms"], start=1):
            lines.append(f"| {rank} | {item['name']} | `{-item['delta']:+.4f}` nats | {item['cost_label']} | `{item['gain_per_ms']:.6f}` |")
    else:
        # Review fix: MISSING / INCOMPLETE / INVALID candidates are unscored, not "no lift"; the fallback
        # applies only when every candidate arm is VALID and none lifts.
        unscored = [n for n, r in scored["arms"].items()
                    if not n.startswith("X0_ctrl_") and r["status"] != "VALID"]
        lines.append(f"No VALID candidate arm lifted the gate (delta <= -{fl.get('f', 0.0057):.4f}).")
        if unscored:
            lines.append(f"Fallback withheld: {len(unscored)} candidate arm(s) unscored ({', '.join(unscored)}); "
                         "rerun or declare them failed before deciding.")
        else:
            lines.append(f"**Fallback recommendation:** `{FALLBACK_RECOMMENDATION}`.")
    lines.append("")

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Root directory containing arm results")
    ap.add_argument("--spec", type=Path, default=DEFAULT_SPEC, help="Capacity ladder specification JSON")
    ap.add_argument("--val-bytes", type=int, default=None, help="Validation bytes for bpb computation")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional output path for JSON score report")
    args = ap.parse_args()

    try:
        scored = score_ladder(args.root, args.spec, val_bytes=args.val_bytes)
    except Exception as e:
        sys.stderr.write(f"Error executing scorer: {e}\n")
        sys.exit(1)

    report_md = format_markdown_report(scored)
    print(report_md)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        # Prepare JSON-serializable dict
        serializable = {
            "root": str(args.root),
            "spec_path": str(args.spec),
            "floor": scored["floor"],
            "lifting_arms": scored["lifting_arms"],
            "bpb_info": scored["bpb_info"],
            "arms": {
                name: {
                    "status": res["status"],
                    "invalid_reason": res.get("invalid_reason"),
                    "warn": res.get("warn"),
                    "delta": res.get("delta"),
                    "verdict": res.get("verdict"),
                    "val_records": res.get("val_records", {}),
                    "train_tail": res.get("train_tail"),
                    "moe_stats": res.get("moe_stats"),
                    "trend": res.get("trend"),
                    "bpb": res.get("bpb"),
                    "restart_segments_discarded": res.get("restart_segments_discarded", 0),
                }
                for name, res in scored["arms"].items()
            },
        }
        args.json_out.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    sys.exit(0)


if __name__ == "__main__":
    main()
