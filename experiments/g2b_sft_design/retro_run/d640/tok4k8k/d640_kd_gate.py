"""CPU-only D640 sealed CE-vs-KD gate. Reads a recipe (+ optional paired receipts); never trains or scores."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from compare_bpb_pair import compare, require

HERE = Path(__file__).parent
SHA = re.compile("[a-f0-9]{64}")


def missing(recipe):
    """Static shape/consistency diagnostic only: first missing/contradictory field, else None.
    A clean result never authorizes anything; shapes and self-declared booleans are unverified claims."""
    s, sh, c, ch = (recipe[k] for k in ("student", "shared", "control", "challenger"))
    t, ev = ch["teacher"], ch["event_semantics"]
    pin = json.loads((HERE / "eval_bpb_panel_abi_v2.json").read_text())["arms"].get(s["vocab"])
    if pin is None or pin["tokenizer_sha256"] != s["tokenizer_sha256"]:
        return "student.tokenizer_sha256", "differs from sealed ABI-v2 pin"
    p = recipe["panel"]
    if (p["rows"], p["answer_bytes"]) != (pin["rows"], pin["answer_bytes"]):
        return "panel", "rows/answer bytes differ from sealed ABI-v2 pin"
    if t["tokenizer_sha256"] != s["tokenizer_sha256"]:
        # general cross-tokenizer science needs a disjoint-event-map certifier that does not exist here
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


# Certifiers that would have to verify artifacts from bytes before any authorization. None exist yet.
REQUIRED_CERTIFIERS = (
    "teacher checkpoint + template bytes hash-verified against pins",
    "same-context ID->event partition (cross-tokenizer: disjoint event map) recomputed from tokenizer bytes",
    "full-head unfiltered top-K rank/tau + tail mass recomputed from scorer output, with probability intervals",
    "training-row hashes recomputed from the SFT records bytes and checked against sealed panel rows",
    "trained checkpoints hashed from files and bound to run manifests (base, seed, steps, bytes, selection)",
)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def leakage(train_hashes, panel_hashes):
    require(not (set(train_hashes) & set(panel_hashes)), "training rows overlap sealed panel (leakage)")


def paired_diagnostic(recipe, baseline, candidate):
    """Postrun paired metrics against the guards. Diagnostic only: self-reported receipts cannot authorize."""
    g, ch = recipe["guards"], recipe["challenger"]
    pins = json.loads((HERE / "eval_bpb_panel_abi_v2.json").read_text())["arms"]
    r = compare(baseline, candidate, recipe["control"]["checkpoint_sha256"], ch["checkpoint_sha256"], pins)
    require(r["baseline"]["vocab"] == r["candidate"]["vocab"] == recipe["student"]["vocab"],
            "arms are not the recipe tokenizer")
    ci = r["uncertainty"]["paired_item_bpb_improvement_pct"]
    pooled = r["pooled"]
    clears = (pooled["candidate_bpb_improvement_pct"] >= g["min_bpb_gain_pct"] and ci[0] > g["ci_lower_gt_pct"]
              and pooled["candidate_clean_ending_delta_pp"] >= g["min_clean_end_delta_pp"]
              and all(m["candidate_bpb_improvement_pct"] >= -g["max_panel_bpb_regression_pct"]
                      for m in r["panels"].values()))
    return dict(report=r, guards_clear_on_reported_numbers=clears)


def decide(recipe, baseline=None, candidate=None):
    """Always fails closed: no authorization or promotion until REQUIRED_CERTIFIERS exist and pass."""
    gap = missing(recipe)
    out = dict(decision="no-go", incumbent="ce", authorizes_lease=False, authorizes_promotion=False,
               arm_kind="same_tokenizer" if recipe["challenger"]["teacher"]["tokenizer_sha256"] ==
               recipe["student"]["tokenizer_sha256"] else "cross_tokenizer_unsupported",
               blocked_by_unimplemented_certifiers=list(REQUIRED_CERTIFIERS))
    if gap:
        out.update(first_missing_receipt=gap[0], reason=gap[1])
    else:
        out.update(first_missing_receipt="independent byte-level certifiers", reason="static shape passes; claims unverified")
    if baseline is not None and candidate is not None:
        out["paired_diagnostic"] = paired_diagnostic(recipe, baseline, candidate)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", type=Path, default=HERE / "d640_sealed_kd_recipe.json")
    ap.add_argument("--control", type=Path)
    ap.add_argument("--challenger", type=Path)
    a = ap.parse_args()
    recipe = json.loads(a.recipe.read_text())
    pair = (json.loads(a.control.read_text()), json.loads(a.challenger.read_text())) if a.control and a.challenger else (None, None)
    print(json.dumps(decide(recipe, *pair), indent=2, sort_keys=True))
    raise SystemExit(2)


if __name__ == "__main__":
    main()
