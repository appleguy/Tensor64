"""CPU-only D640 sealed CE-vs-KD gate. Reads a recipe (+ optional paired receipts); never trains or scores."""
import argparse
import json
from pathlib import Path
import re

from compare_bpb_pair import compare, require

HERE = Path(__file__).parent
SHA = re.compile("[a-f0-9]{64}")


def missing(recipe):
    """Return the first missing/contradictory receipt as a dotted path + reason, else None."""
    s, sh, c, ch = (recipe[k] for k in ("student", "shared", "control", "challenger"))
    t, ev = ch["teacher"], ch["event_semantics"]
    pin = json.loads((HERE / "eval_bpb_panel_abi_v2.json").read_text())["arms"].get(s["vocab"])
    if pin is None or pin["tokenizer_sha256"] != s["tokenizer_sha256"]:
        return "student.tokenizer_sha256", "differs from sealed ABI-v2 pin"
    p = recipe["panel"]
    if (p["rows"], p["answer_bytes"]) != (pin["rows"], pin["answer_bytes"]):
        return "panel", "rows/answer bytes differ from sealed ABI-v2 pin"
    if t["tokenizer_sha256"] != s["tokenizer_sha256"]:
        return "challenger.teacher.tokenizer_sha256", "teacher tokenizer != student tokenizer; support is not event probability"
    for path, v in (("challenger.teacher.checkpoint_sha256", t["checkpoint_sha256"]),
                    ("challenger.teacher.template_sha256", t["template_sha256"]),
                    ("challenger.event_semantics.id_to_event_partition_sha256", ev["id_to_event_partition_sha256"]),
                    ("challenger.event_semantics.topk_rank_receipt_sha256", ev["topk_rank_receipt_sha256"])):
        if not (isinstance(v, str) and SHA.fullmatch(v)):
            return path, "missing sha256 pin"
    if not (ev["same_context"] is True and ev["full_head_unfiltered_topk"] is True):
        return "challenger.event_semantics", "same-context full-head unfiltered top-K not certified"
    if ev["probability_precision"] == "rounded-logprob":
        return "challenger.event_semantics.probability_precision", "rounded log-probs need certified intervals"
    tail, tau = ev["tail_mass_upper_bound"], ev["tau"]
    if not (isinstance(tail, (int, float)) and isinstance(tau, (int, float)) and 0 <= tau <= 1 and 0 <= tail < 1):
        return "challenger.event_semantics.tail_mass_upper_bound", "uncertified or truncated hidden mass"
    for path, v in (("shared.base_checkpoint_sha256", sh["base_checkpoint_sha256"]),
                    ("control.checkpoint_sha256", c["checkpoint_sha256"]),
                    ("challenger.checkpoint_sha256", ch["checkpoint_sha256"])):
        if not (isinstance(v, str) and SHA.fullmatch(v)):
            return path, "missing sha256 pin"
    if c["checkpoint_sha256"] == ch["checkpoint_sha256"]:
        return "challenger.checkpoint_sha256", "identical to control"
    if c["kd_weight"] != 0 or not ch["kd_weight"] > 0:
        return "kd_weight", "control must be CE-only and challenger KD>0"
    for k in ("text_bytes", "optimizer_steps"):
        if not isinstance(sh[k], int) or sh[k] <= 0:
            return "shared." + k, "unmatched exposure not pinned"
    if sh["checkpoint_selection"] != "final":
        return "shared.checkpoint_selection", "must be fixed final, not best-of"
    if not recipe.get("train_row_sha256_file"):
        return "train_row_sha256_file", "leakage check needs training row hashes"
    return None


def leakage(train_hashes, panel_hashes):
    require(not (set(train_hashes) & set(panel_hashes)), "training rows overlap sealed panel (leakage)")


def evidence(recipe, baseline, candidate):
    """Paired evidence verdict against gain and ending-rate guards; returns lease trigger when it passes."""
    g, ch = recipe["guards"], recipe["challenger"]
    pins = json.loads((HERE / "eval_bpb_panel_abi_v2.json").read_text())["arms"]
    r = compare(baseline, candidate, recipe["control"]["checkpoint_sha256"], ch["checkpoint_sha256"], pins)
    require(r["baseline"]["vocab"] == r["candidate"]["vocab"] == recipe["student"]["vocab"],
            "arms are not the recipe tokenizer")
    ci = r["uncertainty"]["paired_item_bpb_improvement_pct"]
    pooled = r["pooled"]
    ok = (pooled["candidate_bpb_improvement_pct"] >= g["min_bpb_gain_pct"] and ci[0] > g["ci_lower_gt_pct"]
          and pooled["candidate_clean_ending_delta_pp"] >= g["min_clean_end_delta_pp"]
          and all(m["candidate_bpb_improvement_pct"] >= -g["max_panel_bpb_regression_pct"]
                  for m in r["panels"].values()))
    return dict(report=r, decision="kd-passes-paired-guards" if ok else "keep-ce",
                lease_trigger="request formal GPU lease for KD adoption confirmation (new seed); no command issued" if ok else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", type=Path, default=HERE / "d640_sealed_kd_recipe.json")
    ap.add_argument("--control", type=Path)
    ap.add_argument("--challenger", type=Path)
    a = ap.parse_args()
    recipe = json.loads(a.recipe.read_text())
    gap = missing(recipe)
    if gap:
        out = dict(decision="no-go", incumbent="ce", first_missing_receipt=gap[0], reason=gap[1])
    elif a.control and a.challenger:
        out = evidence(recipe, json.loads(a.control.read_text()), json.loads(a.challenger.read_text()))
    else:
        out = dict(decision="no-go", incumbent="ce", first_missing_receipt="paired trained receipts", reason="not supplied")
    print(json.dumps(out, indent=2, sort_keys=True))
    raise SystemExit(0 if out["decision"] != "no-go" else 2)


if __name__ == "__main__":
    main()
