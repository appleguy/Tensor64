#!/usr/bin/env python3
"""Canonical, deterministic audit of generated Tensor64 teacher responses.

Operates only on copied private run outputs; does not infer factual correctness.
Retains structurally rejected responses and records exact exception reasons.
"""
import argparse
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import forge


def audit(packets: pathlib.Path, model_dir: pathlib.Path, report: pathlib.Path):
    results = {"schema": "t64-teacher-authoring-audit-v1",
               "source": str(model_dir), "packets": {}, "accepted": 0,
               "structurally_valid": 0, "model_outputs": 0,
               "independent_fact_reviewed": 0, "role": "train-only-drafts",
               "not_heldout": True,
               "notes": "Structural validation is not independent truth review; no output is training-approved."}
    model_identity_path = model_dir / "MODEL.json"
    model = json.loads(model_identity_path.read_text(encoding="utf-8")) if model_identity_path.exists() else {}
    model_label = f"{model.get('repository',model_dir.name)}@{model.get('revision','unknown')}"
    for folder in sorted(packets.iterdir()):
        if not folder.is_dir() or not (folder / "packet.json").exists():
            continue
        packet = json.loads((folder / "packet.json").read_text(encoding="utf-8"))
        output = model_dir / "packets" / folder.name / "response.json"
        status = {"generated": output.exists(), "valid": False, "drafts": 0, "error": None}
        if output.exists():
            results["model_outputs"] += 1
            try:
                normalized = forge.normalize_drafts(packet, json.loads(output.read_text(encoding="utf-8")), model_label)
                status["valid"] = True
                status["drafts"] = len(normalized["candidates"])
                results["structurally_valid"] += status["drafts"]
                private_output = model_dir / "normalized" / f"{folder.name}.json"
                private_output.parent.mkdir(parents=True, exist_ok=True)
                private_output.write_text(json.dumps(normalized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            except Exception as exc:
                status["error"] = f"{type(exc).__name__}: {exc}"
        else:
            raw = model_dir / "packets" / folder.name / "final_text.txt"
            status["error"] = "no strict JSON response" if raw.exists() else "no model response"
        results["packets"][folder.name] = status
    results["total_requested_drafts"] = sum(
        json.loads((folder / "packet.json").read_text(encoding="utf-8"))["count"]
        for folder in packets.iterdir() if folder.is_dir() and (folder / "packet.json").exists()
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--packets", type=pathlib.Path, required=True)
    p.add_argument("--model-dir", type=pathlib.Path, required=True)
    p.add_argument("--report", type=pathlib.Path, required=True)
    args = p.parse_args()
    print(json.dumps(audit(args.packets, args.model_dir, args.report), indent=2))
