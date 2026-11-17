#!/usr/bin/env python3
"""b-913l.4.1 cell on W680 (RTX 3090, CUDA): same recipe as cap41_cell.sh. usage: cap41_cell_win.py ARM SEED [--perf compile|eager] [--steps N]
Root R=C:/w680/cap41 (code in experiments/, data in data/, outputs in out/). Resumable per stage; pretrain retries from latest.pt."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path

R = Path(r"C:/w680/cap41"); PY = r"C:\w680\t64\Scripts\python.exe"; X = "experiments/capacity_screen_41"; SC = "experiments/teacher_transfer_v1/scorecard_v1"
TOK = {"P8": R / "data/mix-8192.json", "F8": R / "data/mix-8192.json", "P16": R / "data/p1_tokenizer.json"}
ARCH = {"P8": "arch_primary_8k.json", "F8": "arch_fallback_8k.json", "P16": "arch_primary_16k.json"}
PERF_COMPILE = "--compile model --defer-telemetry --fused-ce chunked --pinned-prefetch --moe-fast compact --engram-vector-hash --device-telemetry --defer-stats --moe-telemetry-log-only --s2-no-sync --moe-dispatch static".split()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(cmd, log, env=None):
    with open(log, "ab") as f:
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=R, env={**os.environ, "PYTHONPATH": str(R), "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "0", **(env or {})})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("arm"); ap.add_argument("seed", type=int)
    ap.add_argument("--perf", default="compile"); ap.add_argument("--steps", type=int, default=3052); ap.add_argument("--out", default="out")
    a = ap.parse_args()
    arm, s = a.arm, a.seed; runn = f"{arm}-s{s}"; O = R / a.out; (O / "logs").mkdir(parents=True, exist_ok=True)
    tag = "16k" if arm == "P16" else "8k"; tok = TOK[arm]; L = lambda m: open(O / "logs/cells.log", "a").write(f"{time.strftime('%FT%TZ', time.gmtime())} {runn} {m}\n")
    if not (O / runn / "final.pt").exists():
        for t in range(1, 7):
            perf = PERF_COMPILE if (a.perf == "compile" and t <= 2) else []
            L(f"pretrain try {t} perf={'compile' if perf else 'eager'}")
            run([PY, "-m", "experiments.t64_quality.train_t64cs", "--data-dir", f"data/{tag}", "--tokenizer", str(tok), "--arch-file", f"{X}/{ARCH[arm]}",
                 "--save-dir", str(O / runn), "--seed", str(s), "--device", "cuda", "--no-persona-eval", "--mix", "fineweb=1", "--batch-size", "16", "--grad-accum", "4",
                 "--seq-len", "256", "--steps", str(a.steps), "--warmup", "100", "--lr", "1e-3", "--lr-schedule", "wsd", "--wsd-cooldown-frac", "0.15", "--min-lr-frac", "0.1",
                 "--qat-bits", "4", "--qat-scale", "q15", "--finite-guard", "abort", "--ckpt-every", "250", "--latest-generations", "2", "--val-every", "500",
                 "--val-seqs", "256", "--log-every", "20", "--g2b-diagnostic-screen", *perf], O / f"logs/{runn}.pre.log")
            if (O / runn / "final.pt").exists():
                break
            time.sleep(30)
    if not (O / runn / "final.pt").exists():
        L("FAIL pretrain"); return 1
    if not (O / f"{runn}-sft" / "final.pt").exists():
        run([PY, "experiments/g2b_sft_design/sft_open.py", "--base", str(O / runn / "final.pt"), "--base-sha", sha(O / runn / "final.pt"), "--tokenizer", str(tok), "--batch", "32", "--micro", "16",
             "--device", "cuda:0", "--profile", "--records", "data/records_fit8k16k.jsonl", "--seed", str(s), "--out", str(O / f"{runn}-sft"), "--epochs", "2", "--lr", "1e-4", "--warmup", "8"], O / f"logs/{runn}.sft.log")
    if not (O / f"{runn}-sft" / "final.pt").exists():
        L("FAIL sft"); return 1
    for c in (runn, f"{runn}-sft"):
        if not (O / f"{c}.bpb.json").exists():
            with open(O / f"{c}.bpb.json", "wb") as f:
                subprocess.call([PY, f"{X}/heldout_bpb.py", "--checkpoint", str(O / c / "final.pt"), "--shards", f"data/{tag}", "--device", "cuda:0"], stdout=f, stderr=open(O / f"logs/{runn}.bpb.err", "ab"), cwd=R, env={**os.environ, "PYTHONPATH": str(R)})
    g = O / f"{runn}.gen.jsonl"
    run([PY, f"{SC}/gen_baseline.py", "--checkpoint", str(O / f"{runn}-sft" / "final.pt"), "--tokenizer", str(tok), "--tokenizer-sha", sha(tok), "--single", "data/single20.jsonl",
         "--multi", f"{SC}/multiturn_panel10.jsonl", "--out", str(g), "--threads", "8"], O / f"logs/{runn}.gen.log")
    for j in ("qwen", "deepseek"):
        run([PY, f"{SC}/judge.py", "--gen", str(g), "--out", str(O / f"{runn}.judge_{j}.jsonl"), "--judge", j], O / f"logs/{runn}.judge.log")
    run([PY, f"{SC}/aggregate.py", "--gen", str(g), "--judge", f"qwen={O / (runn + '.judge_qwen.jsonl')}", "--judge", f"deepseek={O / (runn + '.judge_deepseek.jsonl')}", "--out", str(O / f"{runn}.scorecard.json")], O / f"logs/{runn}.judge.log")
    (O / f"{runn}.done").touch(); L("DONE"); return 0


if __name__ == "__main__":
    sys.exit(main())
