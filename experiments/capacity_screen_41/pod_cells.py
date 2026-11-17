#!/usr/bin/env python3
"""b-913l.4.1 on a multi-GPU Runpod pod (t64pod kind=experiment): GPU i runs seed 1996+i, cells P8, F8, P16 in that order, so each seed's
three arms share one GPU. Per cell: 50M-token pretrain (compile, then eager on retry) -> chat1m SFT (+profile) -> held-out BPB.
Outputs under /workspace/t64/results/<run>/: SFT final.pt, BPB json, logs, progress. Scratch (pretrain checkpoints, caches) stays on the container disk /root/t64scratch (not returned): the network volume quota is far below the ~15 GB/cell of checkpoints.
Scorecards run locally on the returned SFT checkpoints."""
import hashlib, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

T = Path("/workspace/t64"); R = T / "repo"; S = Path("/root/t64scratch"); O = T / "results"; D = T / "data"
X = "experiments/capacity_screen_41"; PY = sys.executable
TOK = {"P8": T / "tokenizer/mix-8192.json", "F8": T / "tokenizer/mix-8192.json", "P16": T / "tokenizer/p1_tokenizer.json"}
ARCH = {"P8": "arch_primary_8k.json", "F8": "arch_fallback_8k.json", "P16": "arch_primary_16k.json"}
PERF = "--compile model --defer-telemetry --fused-ce chunked --pinned-prefetch --moe-fast compact --engram-vector-hash --device-telemetry --defer-stats --moe-telemetry-log-only --s2-no-sync --moe-dispatch static".split()
STEPS = 3052


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(cmd, log, gpu, cwd=R):
    with open(log, "ab") as f:
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env={**os.environ, "PYTHONPATH": str(R), "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONDONTWRITEBYTECODE": "1"})


def cell(gpu, arm, seed):
    name = f"{arm}-s{seed}"; tag = "16k" if arm == "P16" else "8k"; tok = TOK[arm]; sd = S / name; od = O / name; od.mkdir(parents=True, exist_ok=True); S.mkdir(exist_ok=True)
    log = lambda m: print(f"{time.strftime('%FT%TZ', time.gmtime())} gpu{gpu} {name} {m}", flush=True)
    for t in range(1, 5):
        if (sd / "final.pt").exists():
            break
        perf = PERF if t <= 2 else []
        log(f"pretrain try {t} {'compile' if perf else 'eager'}")
        run([PY, "-m", "experiments.t64_quality.train_t64cs", "--data-dir", str(D / tag), "--tokenizer", str(tok), "--arch-file", f"{X}/{ARCH[arm]}", "--save-dir", str(sd),
             "--seed", str(seed), "--device", "cuda", "--no-persona-eval", "--mix", "fineweb=1", "--batch-size", "16", "--grad-accum", "4", "--seq-len", "256", "--steps", str(STEPS),
             "--warmup", "100", "--lr", "1e-3", "--lr-schedule", "wsd", "--wsd-cooldown-frac", "0.15", "--min-lr-frac", "0.1", "--qat-bits", "4", "--qat-scale", "q15",
             "--finite-guard", "abort", "--ckpt-every", "500", "--keep-ckpts", "1", "--latest-generations", "1", "--val-every", "500", "--val-seqs", "256", "--log-every", "20", "--g2b-diagnostic-screen", *perf],
            od / "pretrain.log", gpu)
    if not (sd / "final.pt").exists():
        log("FAIL pretrain"); return
    shutil.copy(sd / "progress.jsonl", od / "pretrain_progress.jsonl") if (sd / "progress.jsonl").exists() else None
    sft = S / f"{name}-sft"
    if not (sft / "final.pt").exists():
        run([PY, "experiments/g2b_sft_design/sft_open.py", "--base", str(sd / "final.pt"), "--base-sha", sha(sd / "final.pt"), "--tokenizer", str(tok), "--batch", "32", "--micro", "16",
             "--device", "cuda:0", "--profile", "--records", str(D / "records_fit8k16k.jsonl"), "--seed", str(seed), "--out", str(sft), "--epochs", "2", "--lr", "1e-4", "--warmup", "8"], od / "sft.log", gpu)
    if not (sft / "final.pt").exists():
        log("FAIL sft"); return
    for c, p in ((name, sd / "final.pt"), (name + "-sft", sft / "final.pt")):
        with open(od / f"{c}.bpb.json", "wb") as f:
            subprocess.call([PY, f"{X}/heldout_bpb.py", "--checkpoint", str(p), "--shards", str(D / tag), "--device", "cuda:0"], stdout=f, stderr=open(od / "bpb.err", "ab"), cwd=R,
                            env={**os.environ, "PYTHONPATH": str(R), "CUDA_VISIBLE_DEVICES": str(gpu)})
    for f in ("sft_log.jsonl", "profile_top.txt", "run_meta.json"):
        if (sft / f).exists():
            shutil.copy(sft / f, od / f"sft_{f}")
    shutil.copy(sft / "final.pt", od / "sft_final.pt")
    (od / "pretrain_final.sha256").write_text(sha(sd / "final.pt") + "\n")
    shutil.rmtree(sd, ignore_errors=True); shutil.rmtree(sft, ignore_errors=True)
    log("DONE")


def chain(gpu, seed):
    for arm in ("P8", "F8", "P16"):
        cell(gpu, arm, seed)


def main():
    for k, d in (("TMPDIR", "tmp"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"), ("HF_HOME", "hf"), ("PIP_CACHE_DIR", "pip"), ("XDG_CACHE_HOME", "xdg")):
        os.environ[k] = str(S / d); (S / d).mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ths = [threading.Thread(target=chain, args=(i, 1996 + i)) for i in range(n)]
    [t.start() for t in ths]; [t.join() for t in ths]
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
