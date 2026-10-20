"""Held-out paraphrased IF confirmation of DPO s50 (ledger 2026-10-19 20:35): eval_ifeval_lite_v1.py on
ifeval_en_paraphrase_v1.jsonl (IFP, never seen in training wording) x 5 seeds for L97n (base), DPO s50 and DPO s100.
Adoption rule (pre-registered 20:35, before any IFP generation): DPO s50 becomes the IF best only if its pooled IFP
prompt-strict lift over L97n has a 95% prompt-bootstrap CI above 0. Usage: launcher.py <gpu> <fixture sha256>.
Outputs evals\\direct_<label>_ifeval_ifp_v1_seed<s>; resumable (skips a seed whose receipt exists). Log: HERE\\launcher.log."""
from __future__ import annotations
import datetime, hashlib, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(r"T:\z-scratch\t64q1"); REPO = ROOT / "repo"; T64 = REPO / "experiments" / "t64_quality"
HERE = ROOT / "direct" / "IFP_heldout"
PY = r"E:\Tensor64\corpus-cache\tools\english_facts_venv\Scripts\python.exe"
TOK = r"E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\tokenizer.json"
FIXTURE = T64 / "ifeval_en_paraphrase_v1.jsonl"
ARMS = {"L97n_ifc12_c96_e1_on_L231": ROOT / "runs" / "longq_L97n_ifc12_c96_e1_on_L231_20261013",
        "DPOoff_L97n_lr5e-6_s50": ROOT / "runs" / "direct_DPOoff_L97n_lr5e-6_s50",
        "DPOoff_L97n_lr5e-6_s100": ROOT / "runs" / "direct_DPOoff_L97n_lr5e-6_s100"}
SEEDS = [1996, 1997, 1998, 1999, 2000]
ENV = os.environ.copy()
ENV.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": sys.argv[1], "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": str(REPO)})


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def say(msg):
    with (HERE / "launcher.log").open("a", encoding="utf-8") as log:
        log.write(f"[launcher {datetime.datetime.now().isoformat()}] {msg}\n")


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    if sha(FIXTURE) != sys.argv[2]:
        say("fixture sha256 differs from argv; no evals"); sys.exit(1)
    ok = True
    for label, run_dir in ARMS.items():
        rc = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
        ck, ck_sha = run_dir / "final.pt", rc.get("checkpoint_sha256") or rc.get("final_checkpoint_sha256")
        if sha(ck) != ck_sha:
            say(f"{label}: checkpoint sha differs from its receipt; skipped"); ok = False; continue
        for s in SEEDS:
            out = ROOT / "evals" / f"direct_{label}_ifeval_ifp_v1_seed{s}"
            if (out / "receipt.json").is_file():
                say(f"skip {label} seed {s} (done)"); continue
            argv = [PY, "-u", T64 / "eval_ifeval_lite_v1.py", "--checkpoint", ck, "--checkpoint-sha256", ck_sha,
                    "--tokenizer", TOK, "--outdir", out, "--device", "cuda", "--max-new-tokens", "128", "--seed", str(s),
                    "--fixture", FIXTURE]
            say(f"start {label} seed {s}")
            with (HERE / f"{label}_seed{s}.log").open("a", encoding="utf-8") as jl:
                r = subprocess.run([str(a) for a in argv], cwd=REPO, env=ENV, stdout=jl, stderr=subprocess.STDOUT)
            say(f"exit {label} seed {s} rc={r.returncode}")
            ok &= r.returncode == 0
    say(f"finished ok={ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
