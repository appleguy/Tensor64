"""DPO-off on L97n (wave31 grade, ledger 2026-10-19 15:58), run DIRECTLY on cuda:1 while the queue chain (deployed at
2867c78, no `dpo` kind) is still running L256. Arms: lr 5e-6 and 5e-5, beta 0.1, 1 epoch, batch 8, warmup 100 on the
40,651 ifc12 teacher pairs (sha 7598b5bf...). The DPO trainer + dpo_utils from main are staged under HERE/pkg (namespace
packages merge with the deployed repo on PYTHONPATH); every other module is the deployed repo's (unchanged since 2867c78).
Then evals per arm with the queue's argv shapes: 48x128 greedy + sampled, MC600 factual, IFEval lite x5, ext x5; plus
ext x5 for L97n itself (no ext rows exist). Outputs: runs\\direct_<arm>, evals\\direct_<arm>_*. Resumable: finished
steps (receipt.json present) are skipped. Log: HERE\\launcher.log.
v2 (16:45, ledger): pure DPO at lr 5e-6 collapsed (chosen log-prob -107 -> -558 nats by step 580/5082, loss ~0) and was
killed. Arms now: RPO (DPO + 1.0 x chosen NLL/token) at lr 5e-6 for 1 epoch, and pure DPO stopped at step 100 (pre-collapse).
v3 (18:20, ledger): v2 graded - DPO s100 PS +.090 [+.062,+.117] vs L97n, MC equal, but clean EOS .946 (loops on formatting
prompts); RPO 1 epoch PS +.015 n.s. v3 arms keep the early stop and test whether a shorter run or the NLL anchor removes the
loops: DPO s50, RPO a1 s100, RPO a1 s200."""
from __future__ import annotations
import datetime, hashlib, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(r"T:\z-scratch\t64q1"); REPO = ROOT / "repo"
HERE = ROOT / "direct" / "DPO_off_L97n"
PY = r"E:\Tensor64\corpus-cache\tools\english_facts_venv\Scripts\python.exe"
TOK = r"E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\tokenizer.json"
T64 = REPO / "experiments" / "t64_quality"
BASE_ID = "L97n_ifc12_c96_e1_on_L231"
BASE_DIR = ROOT / "runs" / f"longq_{BASE_ID}_20261013"
PAIRS = ROOT / "dpo_ifc12_20261019" / "teacher_pairs_ifc12_train.jsonl"
PAIRS_SHA = "7598b5bf0e3a7de9d3b2ef6f09fec073310c8aa71dc325589b0ec4a714d89b28"
ARMS = {"DPOoff_L97n_lr5e-6_s50": ["--lr", "5e-6", "--max-steps", "50"],
        "RPOoff_L97n_a1_lr5e-6_s100": ["--lr", "5e-6", "--sft-alpha", "1.0", "--max-steps", "100"],
        "RPOoff_L97n_a1_lr5e-6_s200": ["--lr", "5e-6", "--sft-alpha", "1.0", "--max-steps", "200"]}
SEEDS = [1996, 1997, 1998, 1999, 2000]
EXT = T64 / "ifeval_en_ext_v1.jsonl"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def say(msg):
    with (HERE / "launcher.log").open("a", encoding="utf-8") as log:
        log.write(f"[launcher {datetime.datetime.now().isoformat()}] {msg}\n")


ENV = os.environ.copy()
ENV.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1", "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": f"{HERE / 'pkg'};{REPO}"})


def run(name, argv, done_marker: Path):
    if done_marker.is_file():
        say(f"skip {name} (done: {done_marker})"); return True
    say(f"start {name} argv={json.dumps([str(a) for a in argv])}")
    with (HERE / f"{name}.log").open("a", encoding="utf-8") as jl:
        r = subprocess.run([str(a) for a in argv], shell=False, cwd=REPO, env=ENV, stdout=jl, stderr=subprocess.STDOUT)
    say(f"exit {name} rc={r.returncode}")
    return r.returncode == 0


def evals(label, ck: Path, ck_sha, ext_only=False):
    ev = ROOT / "evals"
    ok = True
    if not ext_only:
        out = ev / f"direct_{label}_48x128"
        ok &= run(f"{label}_eval", [PY, "-u", T64 / "eval_english_facts_checkpoint_v2.py", "--checkpoint", ck,
                  "--checkpoint-sha256", ck_sha, "--tokenizer", TOK, "--outdir", out, "--device", "cuda", "--limit", "48",
                  "--max-new-tokens", "128"], out / "receipt.json")
        out = ev / f"direct_{label}_48x128_sampled"
        ok &= run(f"{label}_eval_sampled", [PY, "-u", T64 / "eval_english_facts_sampled_v1.py", "--checkpoint", ck,
                  "--checkpoint-sha256", ck_sha, "--tokenizer", TOK, "--outdir", out, "--device", "cuda", "--limit", "48",
                  "--max-new-tokens", "128", "--sample-temperature", "0.7", "--top-p", "0.9", "--repetition-penalty",
                  "1.1", "--seed", "1996"], out / "receipt.json")
        out = ev / f"direct_{label}_factual_likelihood_v1" / "factual_likelihood_v1.json"
        ok &= run(f"{label}_factual", [PY, "-u", T64 / "eval_factual_likelihood_v1.py", "--checkpoint", ck,
                  "--tokenizer", TOK, "--device", "cuda", "--label", label, "--out", out], out)
    for fx, fixture in ([] if ext_only else [("lite", None)]) + [("ext", EXT)]:
        for s in SEEDS:
            out = ev / f"direct_{label}_ifeval_{fx}_v1_seed{s}"
            argv = [PY, "-u", T64 / "eval_ifeval_lite_v1.py", "--checkpoint", ck, "--checkpoint-sha256", ck_sha,
                    "--tokenizer", TOK, "--outdir", out, "--device", "cuda", "--max-new-tokens", "128", "--seed", str(s)]
            if fixture is not None:
                argv += ["--fixture", fixture]
            ok &= run(f"{label}_ifeval_{fx}_seed{s}", argv, out / "receipt.json")
    return ok


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    base_ck, base_rc = BASE_DIR / "final.pt", BASE_DIR / "receipt.json"
    rc = json.loads(base_rc.read_text(encoding="utf-8"))
    base_sha = rc.get("checkpoint_sha256") or rc.get("final_checkpoint_sha256")
    if sha(base_ck) != base_sha:
        raise SystemExit("base checkpoint SHA differs from its receipt")
    if sha(PAIRS) != PAIRS_SHA:
        raise SystemExit("pairs SHA mismatch")
    say(f"base {BASE_ID} sha {base_sha}; pairs ok; arms {json.dumps(ARMS)}")
    ok = evals(BASE_ID, base_ck, base_sha, ext_only=True)
    for arm, extra in ARMS.items():
        save = ROOT / "runs" / f"direct_{arm}"
        if not run(f"{arm}_train", [PY, "-u", HERE / "pkg" / "experiments" / "t64_quality" / "train_dpo_v1_from_sft_v1.py",
                   "--base-checkpoint", base_ck, "--base-sha256", base_sha, "--base-receipt", base_rc, "--pairs", PAIRS,
                   "--pairs-sha256", PAIRS_SHA, "--save-dir", save, "--tokenizer", TOK, "--beta", "0.1",
                   *extra, "--epochs", "1.0", "--batch-size", "8", "--warmup", "100", "--device", "cuda"],
                   save / "receipt.json"):
            ok = False; continue
        r = json.loads((save / "receipt.json").read_text(encoding="utf-8"))
        ok &= evals(arm, save / "final.pt", r["checkpoint_sha256"])
    say(f"finished ok={ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
