"""Verify the research artifact's required coverage and reproducible arithmetic."""
import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
report = (root / "report.md").read_text()
cost = json.loads((root / "cost_model_output.json").read_text())
with (root / "cost_table.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))

ids = ["2310.16834", "2406.07524", "2503.09573", "2410.17891",
       "2502.09992", "2508.15487", "2509.26328", "2606.06712",
       "2410.21035", "2506.10892", "2602.21185", "2506.17298",
       "2608.00146", "2606.29215", "2401.10774", "2401.15077",
       "2404.19737", "2602.06036", "2609.32448", "2609.34253",
       "2211.17192", "2504.11295", "2602.08676"]
checks = {
    "all_23_primary_arxiv_lineages_linked": all(f"arxiv.org/" in report and i in report for i in ids),
    "labels_and_unclean": all(x in report for x in ("REPORTED", "ANALYTIC", "HYPOTHESIS", "UNCLEAN")),
    "explicit_non_results_and_lockbox": all(x in report for x in (
        "No Tensor64 quality", "no lockbox training or scoring", "No new training corpus")),
    "admission_cutoff_and_cap": all(x in report for x in (
        "WRX admission snapshot", "2026-10-29 18:00Z", "16 GPU-hours")),
    "cache_pass_and_MoE_union": all(x in report for x in ("J=1", "5.25", "4.40")),
    "cost_rows_match": len(rows) == len(cost["cost_rows"]) == 13,
    "numeric_rows_match": all(
        float(a["stream_MB_per_token_S5MB_r1_phi1"]) == b["stream_MB_per_token_S5MB_r1_phi1"]
        for a, b in zip(rows, cost["cost_rows"])),
    "arithmetic_assertions_passed": len(cost["checks"]) == 12 and all(cost["checks"].values()),
    "no_internal_web_ref_tokens": "turn1view" not in report and "academia" not in report,
}
assert all(checks.values()), checks
receipt = {
    "issue": "SCO-143", "classification": "ANALYTIC / UNCLEAN",
    "result": "passed", "report_check_count": len(checks),
    "arithmetic_check_count": len(cost["checks"]), "checks": checks,
    "commands": ["/opt/homebrew/bin/python3 research/sco143/cost_model.py",
                 "/opt/homebrew/bin/python3 research/sco143/verify_report.py",
                 "/opt/homebrew/bin/git diff --cached --check -- research/sco143"],
    "not_run": ["GPU/model inference", "teacher scoring", "training/distillation",
                "EMU", "PHYS", "N64 end-to-end timing"],
    "scope": "Artifact and arithmetic verification, not empirical validation of model assumptions",
}
(root / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
paths = sorted(p for p in root.iterdir() if p.is_file() and p.name != "SHA256SUMS")
manifest = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in paths)
(root / "SHA256SUMS").write_text(manifest)
print(json.dumps({"result": "passed", "report_checks": len(checks),
                  "arithmetic_checks": len(cost["checks"]), "hashed_files": len(paths)}, indent=2))
