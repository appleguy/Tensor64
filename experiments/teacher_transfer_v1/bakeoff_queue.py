#!/usr/bin/env python3
"""Run the teacher bake-off for a manifest of models in ONE launch: one scorer subprocess per model, one attempt each.

    python bakeoff_queue.py manifest.json --out-dir OUT [--resume] [--timeout 3600]

manifest.json: {"sets": ["fineweb...jsonl", "wikitext...jsonl"],   # same order for every model (windows must pair)
                "defaults": {"device": "cuda:0", "dtype": "bf16", "quant": "none", "bos_token": "<|endoftext|>", "dump_topk": 0},
                "models": [{"label": "q35_4b", "model_dir": "...", "revision_hash": "...", "quant": "nf4", ...overrides}]}
Per model: OUT/<label>.json (scorer result), OUT/<label>.log (stdout+stderr). A failed model writes OUT/<label>.FAILED.json with
the return code and the last 40 log lines and the queue moves on (no retry loop). Finish: OUT/status.json plus
OUT/compare.txt (paired-bootstrap gaps over the finished models that carry per_window rows) and ONE summary line on stdout, so a
launching agent needs a single call and a single report. --resume skips labels whose result JSON already exists.
Python because it launches the torch scorer and calls the numpy compare tool in the same environment."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build_cmd(py: str, scorer: Path, cfg: dict, sets: list[str], out: Path) -> list[str]:
    cmd = [py, str(scorer), "--model-dir", cfg["model_dir"], "--revision-hash", cfg["revision_hash"],
           "--device", cfg.get("device", "cuda:0"), "--dtype", cfg.get("dtype", "bf16"), "--quant", cfg.get("quant", "none"),
           "--bos-token", cfg.get("bos_token", "<|endoftext|>"), "--batch-size", str(cfg.get("batch_size", 1)),
           "--quant-note", cfg.get("quant_note", f"{cfg.get('dtype', 'bf16')} weights, quant={cfg.get('quant', 'none')}"),
           "--out", str(out)]
    if cfg.get("tokenizer"):
        cmd += ["--tokenizer", cfg["tokenizer"]]
    for s in sets:
        cmd += ["--set", s]
    if cfg.get("dump_topk"):
        cmd += ["--dump-topk", str(cfg["dump_topk"]), str(out.with_suffix(".npz"))]
    return cmd


def run_queue(manifest: dict, out_dir: Path, py: str = sys.executable, scorer: Path = HERE / "teacher_bakeoff_v1.py",
              resume: bool = False, timeout: int = 3600) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, dict] = {}
    for m in manifest["models"]:
        cfg = {**manifest.get("defaults", {}), **m}
        label, res, log = cfg["label"], out_dir / f"{cfg['label']}.json", out_dir / f"{cfg['label']}.log"
        if resume and res.exists():
            status[label] = {"state": "skipped_done"}
            continue
        t0 = time.time()
        try:
            with log.open("w") as lf:
                rc = subprocess.run(build_cmd(py, scorer, cfg, manifest["sets"], res), stdout=lf, stderr=subprocess.STDOUT,
                                    timeout=timeout).returncode
            why = f"exit {rc}"
        except subprocess.TimeoutExpired:
            rc, why = -1, f"timeout after {timeout}s"
        wall = round(time.time() - t0, 1)
        if rc == 0 and res.exists():
            d = json.loads(res.read_text())
            status[label] = {"state": "ok", "bpb": d["bits_per_byte"], "tok_per_s": d["prefill_logit_tokens_per_s"],
                             "peak_memory": d["peak_memory"], "quant": d.get("quant", "none"), "wall_s": wall}
        else:
            tail = log.read_text().splitlines()[-40:] if log.exists() else []
            (out_dir / f"{label}.FAILED.json").write_text(json.dumps({"label": label, "why": why, "log_tail": tail}, indent=1))
            status[label] = {"state": "failed", "why": why, "wall_s": wall}
    (out_dir / "status.json").write_text(json.dumps(status, indent=1))
    ok = [k for k, v in status.items() if v["state"] == "ok" and "per_window" in json.loads((out_dir / f"{k}.json").read_text())]
    if len(ok) >= 2:
        import bakeoff_compare as bc
        rows = bc.compare({k: json.loads((out_dir / f"{k}.json").read_text()) for k in ok})
        (out_dir / "compare.txt").write_text("\n".join(
            f"{r['teacher']:32} bpb {r['bpb']:.4f} [{r['ci95'][0]:.4f},{r['ci95'][1]:.4f}]  gap {r['gap_vs_ref']:+.4f} "
            f"[{r['gap_ci95'][0]:+.4f},{r['gap_ci95'][1]:+.4f}] P(beats ref) {r['p_beats_ref']:.3f}" for r in rows) + "\n")
    return status


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifest")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per model")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    st = run_queue(json.loads(Path(a.manifest).read_text()), Path(a.out_dir), resume=a.resume, timeout=a.timeout)
    n = {s: sum(1 for v in st.values() if v["state"] == s) for s in ("ok", "failed", "skipped_done")}
    best = min((v["bpb"], k) for k, v in st.items() if v["state"] == "ok") if n["ok"] else None
    print(f"bakeoff queue done: ok {n['ok']} failed {n['failed']} skipped {n['skipped_done']}; "
          f"best {best[1]} {best[0]:.4f} bpb; status {Path(a.out_dir) / 'status.json'}" if best else
          f"bakeoff queue done: ok 0 failed {n['failed']} skipped {n['skipped_done']}; status {Path(a.out_dir) / 'status.json'}")


if __name__ == "__main__":
    main()
