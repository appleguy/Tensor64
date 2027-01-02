"""Import a model and report which parts of the shared planning pipeline exist."""
import argparse
import json
from pathlib import Path

import whole

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--start", choices=("cold", "preloaded"), default="cold")
    parser.add_argument("--prompt-positions", type=int)
    parser.add_argument("--words", type=int)
    parser.add_argument("--picks", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    work = whole.build(args.model)
    (args.out / "work.json").write_text(json.dumps(work, indent=1) + "\n")
    lines = ["# Model planning report", "", "Import: complete (work.json).", ""]
    paths = {
        "Shared machine prices": ROOT / "planner/inputs/console.json",
        "Whole-reply solver": ROOT / "planner/whole_token/solve_reply.py",
        "Address placement": ROOT / "planner/whole_token/addresses.py",
        "Post-link layout": ROOT / "planner/whole_token/link_layout.py",
    }
    for name, path in paths.items():
        state = "available; integration contract not yet implemented" if path.exists() else "missing"
        lines.append(f"- {name}: {state} ({path}).")
    lines += ["- Price join: missing model-independent machine-price adapter; no prices were assumed.",
              "- Plan, coverage and speedup table: unavailable until a priced plan exists.",
              "- Shared options: imported alternatives are unpriced; none is claimed chosen.",
              "- Start, prompt positions, words and picks: accepted but not applied while the solver is unavailable.",
              "", "Planner outputs, when available, are estimates.", "", "— t64-frontend (Terra 6.1, med)"]
    report = "\n".join(lines) + "\n"
    (args.out / "REPORT.md").write_text(report)
    print(report, end="")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
