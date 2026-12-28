"""CPU-only checkpoint decisions. Also invoked as an isolated script by Slurm."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import subprocess
from urllib.request import urlopen
import tempfile


def read(path):
    value = json.loads(path.read_bytes(), parse_constant=invalid_number)
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {path}")
    return value


def invalid_number(value):
    raise ValueError(f"Nonfinite number {value}")


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Missing or nonfinite measurement")
    return value


def digest(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("Expected a full checkpoint or run identity")
    return value


def validate_plan(plan, looks, first=0):
    if not isinstance(plan, dict):
        raise ValueError("A long run needs a review plan")
    for key in ("hypothesis", "primary", "panel_id", "scorer_id", "question"):
        if not isinstance(plan.get(key), str) or not plan[key].strip():
            raise ValueError(f"Missing review field {key}")
    digest(plan["control_export_sha256"])
    if type(plan["max_steps"]) is not int or plan["max_steps"] < looks[-1]:
        raise ValueError("Run exceeds the planned step budget")
    if number(plan["max_gpu_hours"]) <= 0:
        raise ValueError("Expected a positive compute budget")
    required = {8192, *range(32768, looks[-1]+1, 32768)}
    if any(first < s <= looks[-1] and s not in looks for s in required):
        raise ValueError("Include health at 8192 and every 32768 quality look")


def context(root):
    arm = read(root / "arm/resolved.json")
    recipe = read(root / "next.json")
    plan = recipe.get("review")
    if plan is None:
        plan = read(root / "review-plan.json")
    looks = arm["looks"]
    if not looks or looks != sorted(set(looks)) or looks[-1] > arm["updates"]:
        raise ValueError("Invalid stage schedule")
    parent = recipe.get("parent_step") or 0
    if parent and looks[0] != parent:
        raise ValueError("Parent must be the first look")
    validate_plan(plan, looks, parent)
    return arm, plan, parent


def interval(values):
    lo, estimate, hi = map(number, values)
    if not lo <= estimate <= hi:
        raise ValueError("Invalid paired interval")
    return lo, estimate, hi


def policy(plan, evidence, previous):
    """Positive paired effects favor the candidate. Never spend two ambiguous intervals."""
    lo, _, hi = interval(evidence["effect"])
    everyday_lo, _, everyday_hi = interval(evidence["everyday"])
    if evidence.get("regression") or hi < 0 or everyday_hi < 0:
        return "hold", "Regression in the primary measure or everyday replies"
    secondary = evidence.get("secondary", {})
    if not isinstance(secondary, dict):
        raise ValueError("Expected paired secondary metrics")
    for panel in ("facts", "everyday"):
        metrics = secondary.get(panel, {})
        if not isinstance(metrics, dict):
            raise ValueError(f"Expected paired secondary metrics for {panel}")
        for metric in ("clean", "joint"):
            if metric in metrics and interval(metrics[metric])[2] < 0:
                return "hold", f"Regression in {panel} {metric}"
    if lo > 0 and everyday_lo >= 0:
        return "continue", "Paired improvement with no measured regression"
    if previous == "investigate":
        return "hold", "Two inconclusive intervals"
    return "investigate", plan["question"]


def verify_scores(path, evidence):
    """Read only the configured tracking store. Never follow a URL from an input file."""
    match = re.search(r"/runs/([a-f0-9]{32})$", evidence["evidence"])
    if match is None:
        raise ValueError("Missing MLflow run link")
    rid = match[1]
    uri = os.environ.get("MLFLOW_TRACKING_URI", "http://wrx80:5050").rstrip("/")
    if not uri.startswith(("http://", "https://")):
        raise ValueError("Expected an MLflow tracking server")
    with urlopen(f"{uri}/api/2.0/mlflow/runs/get?run_id={rid}", timeout=10) as reply:
        record = json.load(reply)["run"]
    tags = {item["key"]: item["value"] for item in record["data"]["tags"]}
    identity = {"tensor64.run_id": evidence["run_id"],
                "tensor64.stage": f"train{evidence['step']}",
                "tensor64.receipt_export_sha256": evidence["export_sha256"],
                "tensor64.score.progress.status": "complete",
                "tensor64.score.progress.evidence_sha256": file_digest(path)}
    if (record["info"]["status"] != "FINISHED" or record["info"]["run_id"] != rid
            or any(tags.get(k) != v for k, v in identity.items()) or read(path) != evidence):
        raise ValueError("Matched score record missing or changed")


def file_digest(path):
    out = subprocess.check_output(["zhash", str(path)], text=True, timeout=180)
    return digest(out.split()[0])


def stage_path(root, step, parent):
    if step == parent:
        return Path(read(root / "next.json")["parent_stage"])
    return root / "run" / f"train{step}"


def report_path(root, step):
    return root / "run/reviews" / f"{step}.json"


def scorer_binding_path(root, step):
    return root / "run/reviews/scorers" / f"{step}.json"


def review(root, step):
    root = Path(root)
    result = {"step": step, "decision": "hold"}
    try:
        arm, plan, parent = context(root)
        run = digest(arm["run_id"])
        looks = arm["looks"]
        i = looks.index(step)
        next_step = looks[i+1] if i+1 < len(looks) else None
        prev = looks[i-1] if i else None
        result.update(run_id=run, next_step=next_step, plan=plan, predecessor=prev)
        stage = stage_path(root, step, parent)
        receipt = read(stage / "receipt.json")
        # A branch starts from the parent's actual receipt, bound to the child's declared lineage.
        inherited = step == parent
        expected = arm["lineage"]["parent_run_id"] if inherited else run
        if (receipt["run_id"] != digest(expected) or receipt["step"] != step
                or receipt["status"] not in ("partial", "complete")
                or (stage / "tracking-incomplete.json").exists()):
            raise ValueError("Unfinished or unrelated stage")
        export = digest(receipt["export_sha256"])
        result["export_sha256"] = export
        if inherited and (export != plan["control_export_sha256"]
                          or digest(receipt["resolved_sha"]) != arm["lineage"]["parent_resolved_sha"]):
            raise ValueError("Wrong branch parent")
        data = arm["data"]
        cursor = step * data["global_rows"]
        if receipt["progress"][:2] != [cursor, step]:
            raise ValueError("Unexpected data cursor")
        rows = read(Path(data["path"]) / "manifest.json")["rows"]
        if data.get("prefix"):
            rows += data["prefix"]["rows"]
        if data.get("repeat_rows"):
            if data["repeat_rows"] != rows - data["global_rows"] or data.get("prefix"):
                raise ValueError("Unexpected replay extent")
            result.update(physical_rows=rows, repeated_rows=max(0, cursor - rows))
            rows += data["repeat_rows"]
        if cursor > rows or (next_step and next_step * data["global_rows"] > rows):
            raise ValueError("Base stream exhausted before planned stop")
        splice = data.get("splice") or {}
        start = splice.get("start_row", rows)
        result.update(rows=cursor, base_capacity=rows, overlay_start=splice.get("start_row"),
                      data_sha=arm.get("data_sha"), overlay_sha256=splice.get("overlay_sha256"))
        if next_step and cursor < start < next_step * data["global_rows"]:
            raise ValueError("Missing review at the data change")
        overlay = receipt.get("overlay_rows", 0 if cursor <= start else None)
        if overlay is not None:
            if type(overlay) is not int or not 0 <= overlay <= max(0, cursor-start):
                raise ValueError("Invalid receipt overlay count")
            result.update(base_rows=cursor-overlay, overlay_rows=overlay)
            if overlay * 2 >= cursor:
                raise ValueError("Majority overlay")
        previous = None
        control = plan["control_export_sha256"]
        spent = 0
        if prev:
            prior = read(report_path(root, prev))
            if (prior.get("decision") not in ("continue", "investigate") or prior["run_id"] != run
                    or prior["next_step"] != step or prior["step"] != prev or prior["plan"] != plan):
                raise ValueError("Missing or stale predecessor decision")
            if prior["export_sha256"] != read(stage_path(root, prev, parent) / "receipt.json")["export_sha256"]:
                raise ValueError("Predecessor export changed")
            previous = prior["decision"]
            spent = number(prior["gpu_hours"])
            if prev != 8192 or prev == parent or "evidence" in prior:
                control = prior["export_sha256"]
        seconds = 0 if inherited else number(receipt["seconds"])
        if seconds < 0 or (not inherited and seconds == 0):
            raise ValueError("Invalid stage cost")
        spent += seconds / 3600
        result.update(gpu_hours=spent, baseline_export_sha256=control)
        if not inherited:
            end = receipt["losses"][-1]
            if end["step"] != step:
                raise ValueError("Missing terminal health sample")
            result.update(loss=number(end["loss"]), grad_norm=number(end["grad_norm"]))
        if next_step and not inherited:
            estimate = seconds / (step - (prev or 0)) * (next_step-step) / 3600
            result["next_gpu_hours_estimate"] = estimate
            if spent + estimate > plan["max_gpu_hours"]:
                raise ValueError("Next interval exceeds remaining compute budget")
        if spent >= plan["max_gpu_hours"] and next_step:
            raise ValueError("Compute budget exhausted")
        if inherited or (step == 8192 and next_step and not splice.get("start_row") == cursor):
            decision, reason = "continue", "Verified parent" if inherited else "Healthy initial stage"
            if overlay is None:
                raise ValueError("Missing receipt for consumed overlay rows")
        else:
            scorer = plan["scorer_id"]
            binding_path = scorer_binding_path(root, step)
            if binding_path.exists():
                binding = read(binding_path)
                expected_binding = dict(run_id=run, step=step, export_sha256=export,
                                        planned_scorer_id=scorer)
                scorer = digest(binding["scorer_id"])
                if binding != dict(expected_binding, scorer_id=scorer):
                    raise ValueError("Scorer binding differs from the checkpoint or sealed plan")
                result["scorer_binding"] = binding
            evidence_file = root / "run/reviews/inputs" / f"{step}.json"
            evidence = read(evidence_file)
            keys = dict(run_id=run, step=step, export_sha256=export, baseline_export_sha256=control,
                        primary=plan["primary"], panel_id=plan["panel_id"], scorer_id=scorer)
            if any(evidence.get(k) != v for k, v in keys.items()):
                raise ValueError("Score identity, panel, scorer or control mismatch")
            if not isinstance(evidence.get("evidence"), str) or not evidence["evidence"].strip():
                raise ValueError("Missing linked score evidence")
            verify_scores(evidence_file, evidence)
            # Older, frozen trainers may only have this count in linked evidence.
            if overlay is None:
                overlay = evidence["overlay_rows"]
            elif evidence.get("overlay_rows", overlay) != overlay:
                raise ValueError("Overlay count disagrees with trainer")
            if type(overlay) is not int or not 0 <= overlay <= max(0, cursor-start):
                raise ValueError("Invalid overlay count")
            if evidence.get("unexpected_replay") or overlay * 2 >= cursor:
                raise ValueError("Unexpected repeat or majority overlay")
            result.update(base_rows=cursor-overlay, overlay_rows=overlay, evidence=evidence)
            decision, reason = policy(plan, evidence, previous)
        if decision != "hold" and file_digest(Path(receipt["export"])) != export:
            raise ValueError("Checkpoint export bytes changed")
        if next_step is None and decision != "hold":
            decision, reason = "complete", "Last scheduled look. " + reason
        result.update(decision=decision, reason=reason)
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError, subprocess.SubprocessError) as exc:
        result.update(decision="hold", reason=str(exc))
    return result


def decide(root, step):
    result = review(root, step)
    dest = report_path(root, step)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if not dest.exists() or dest.read_text() != raw:
        with tempfile.NamedTemporaryFile("w", dir=dest.parent, delete=False) as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, dest)
    return result


def check(root, prev, step):
    result = read(report_path(root, prev))
    if (result.get("decision") not in ("continue", "investigate")
            or result.get("next_step") != step or result != review(root, prev)):
        raise ValueError("Checkpoint review missing, stale or held")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["decide", "check"])
    p.add_argument("root", type=Path)
    p.add_argument("step", type=int)
    p.add_argument("next_step", nargs="?", type=int)
    args = p.parse_args()
    try:
        if args.action == "check":
            if args.next_step is None:
                p.error("check needs NEXT_STEP")
            check(args.root, args.step, args.next_step)
        else:
            result = decide(args.root, args.step)
            print(result["decision"], result["reason"])
            if result["decision"] == "hold":
                return 10
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Review blocked: {exc}", file=sys.stderr)
        return 10
    return 0


if __name__ == "__main__":
    sys.exit(main())
