"""On-policy DPO from DPO s50 on L97n (ledger 2026-10-20 07:1x PDT ON-POLICY DPO PRE-REGISTRATION), run DIRECTLY on the RTX 3090
(GPU 2 only). Steps: (1) mine on-policy pairs from DPOoff_L97n_lr5e-6_s50 (10000 prompts, k 8, T 0.9, top-p 0.95, max-new 96,
prompt seed 20261020, sampling seed 1996, --degenerate-rejected); (2) STOP (STOP_low_yield.json) if < 3000 pairs; (3) DPO from the
same checkpoint, reference = that checkpoint, beta 0.1, lr 5e-6, warmup 10, batch 8, exactly 50 optimizer steps (QAT bits come from
the base checkpoint, as in the L256 launcher); (4) MC600 factual + IFEval lite x5, ext x5, IFP x5 (seeds 1996-2000); (5) general NLL
via val_rescore_v1.py (non-gating; a failure is logged and skipped). Rule: see the ledger entry; not changed here. Resumable (receipt
markers). Log: HERE\\launcher.log (ends "finished ok=..."). `--dry-run` prints every argv without executing."""
from __future__ import annotations
import datetime, hashlib, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(r"T:\z-scratch\t64q1"); REPO = ROOT / "repo"; T64 = REPO / "experiments" / "t64_quality"
HERE = ROOT / "direct" / "L97n_onpolicy_dpo"
INPUTS = HERE / "inputs"
PY = r"E:\Tensor64\corpus-cache\tools\english_facts_venv\Scripts\python.exe"
LINGUA_PY = HERE / "lingua_venv" / "Scripts" / "python.exe"
TOK = r"E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\tokenizer.json"
BASE_ID = "DPOoff_L97n_lr5e-6_s50"
BASE_DIR = ROOT / "runs" / f"direct_{BASE_ID}"
BASE_SHA_PREFIX = "202be7ff"
ARM_ID = "ONP_L97n_from_DPOs50"
MINE_DIR = HERE / "mine"
ARM_DIR = ROOT / "runs" / f"direct_{ARM_ID}"
MIN_PAIRS = 3000
FIXTURES = {"lite": None, "ext": T64 / "ifeval_en_ext_v1.jsonl", "ifp": T64 / "ifeval_en_paraphrase_v1.jsonl"}
SEEDS = [1996, 1997, 1998, 1999, 2000]
DRY = "--dry-run" in sys.argv
ENV = os.environ.copy()
ENV.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "2", "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": str(REPO)})


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def say(msg):
    line = f"[launcher {datetime.datetime.now().isoformat()}] {msg}"
    if DRY:
        print(line); return
    with (HERE / "launcher.log").open("a", encoding="utf-8") as log:
        log.write(line + "\n")


def run(name, argv, done_marker: Path):
    if not DRY and done_marker.is_file():
        say(f"skip {name} (done: {done_marker})"); return True
    say(f"start {name} argv={json.dumps([str(a) for a in argv])}")
    if DRY:
        return True
    with (HERE / f"{name}.log").open("a", encoding="utf-8") as jl:
        r = subprocess.run([str(a) for a in argv], shell=False, cwd=REPO, env=ENV, stdout=jl, stderr=subprocess.STDOUT)
    say(f"exit {name} rc={r.returncode}")
    return r.returncode == 0


def evals(label, ck: Path, ck_sha):
    ev = ROOT / "evals"
    out = ev / f"direct_{label}_factual_likelihood_v1" / "factual_likelihood_v1.json"
    ok = run(f"{label}_factual", [PY, "-u", T64 / "eval_factual_likelihood_v1.py", "--checkpoint", ck, "--tokenizer", TOK,
             "--device", "cuda", "--label", label, "--out", out], out)
    for fx, fixture in FIXTURES.items():
        for s in SEEDS:
            out = ev / f"direct_{label}_ifeval_{fx}_v1_seed{s}"
            argv = [PY, "-u", T64 / "eval_ifeval_lite_v1.py", "--checkpoint", ck, "--checkpoint-sha256", ck_sha,
                    "--tokenizer", TOK, "--outdir", out, "--device", "cuda", "--max-new-tokens", "128", "--seed", str(s)]
            if fixture is not None:
                argv += ["--fixture", fixture]
            ok &= run(f"{label}_ifeval_{fx}_seed{s}", argv, out / "receipt.json")
    return ok


def main():
    if not DRY:
        HERE.mkdir(parents=True, exist_ok=True)
    base_ck = BASE_DIR / "final.pt"; base_rc = BASE_DIR / "receipt.json"
    if DRY:
        base_sha = BASE_SHA_PREFIX + "<verified at run time>"
    else:
        base_sha = sha(base_ck)
        rc = json.loads(base_rc.read_text(encoding="utf-8"))
        if not base_sha.startswith(BASE_SHA_PREFIX) or rc.get("checkpoint_sha256") != base_sha:
            say(f"finished ok=False (base checkpoint sha {base_sha} != receipt/pin {BASE_SHA_PREFIX})"); sys.exit(1)
    say(f"base {base_ck} sha256={base_sha}")
    if not (MINE_DIR / "stats.json").is_file() and MINE_DIR.exists() and not DRY:
        partial = MINE_DIR.with_name(f"mine.partial_{datetime.datetime.now():%Y%m%d_%H%M%S}")
        MINE_DIR.rename(partial); say(f"moved incomplete mine dir to {partial}")
    mine = [PY, "-u", T64 / "dpo_onpolicy_mine_v1.py", "--checkpoint", base_ck, "--checkpoint-sha256", base_sha,
            "--checkpoint-receipt", base_rc, "--out", MINE_DIR, "--tokenizer", TOK,
            "--ifc1-requests", INPUTS / "ifc1" / "request.jsonl", "--ifc2-requests", INPUTS / "ifc2" / "request.jsonl",
            "--ifc1-seed-receipt", INPUTS / "build_stats.json", "--ifc2-seed-receipt", INPUTS / "ifc2" / "source.json",
            "--lingua-python", LINGUA_PY, "--count", "10000", "--k", "8", "--temperature", "0.9", "--top-p", "0.95",
            "--max-new", "96", "--prompt-seed", "20261020", "--sampling-seed", "1996", "--batch-size", "256",
            "--device", "cuda", "--degenerate-rejected"]
    if not run("mine", mine, MINE_DIR / "stats.json"):
        say("finished ok=False (mining failed)"); sys.exit(1)
    pairs = MINE_DIR / "pairs.jsonl"
    if DRY:
        n_pairs = None
    else:
        n_pairs = sum(1 for line in pairs.open(encoding="utf-8") if line.strip())
        stats = json.loads((MINE_DIR / "stats.json").read_text(encoding="utf-8"))
        say(f"mined pairs={n_pairs} yield/prompt={stats['pair_yield']:.4f} "
            f"types={stats.get('degenerate_rejected', {}).get('pair_type_counts')}")
        if n_pairs < MIN_PAIRS:
            (HERE / "STOP_low_yield.json").write_text(json.dumps(
                {"reason": "pre-registered stop: miner yielded < 3000 pairs from 10000 prompts", "pairs": n_pairs,
                 "threshold": MIN_PAIRS, "pairs_sha256": sha(pairs), "stats": str(MINE_DIR / "stats.json")}, indent=2) + "\n",
                encoding="utf-8")
            say(f"finished ok=False (STOP low yield: {n_pairs} < {MIN_PAIRS})"); sys.exit(2)
    pairs_sha = "<computed at run time>" if DRY else sha(pairs)
    if not run("dpo", [PY, "-u", T64 / "train_dpo_v1_from_sft_v1.py", "--base-checkpoint", base_ck, "--base-sha256", base_sha,
                       "--base-receipt", base_rc, "--pairs", pairs, "--pairs-sha256", pairs_sha, "--save-dir", ARM_DIR,
                       "--tokenizer", TOK, "--beta", "0.1", "--lr", "5e-6", "--max-steps", "50", "--epochs", "1.0",
                       "--batch-size", "8", "--warmup", "10", "--device", "cuda"], ARM_DIR / "receipt.json"):
        say("finished ok=False (DPO failed)"); sys.exit(1)
    if DRY:
        arm_sha = "<from receipt at run time>"
    else:
        arm_sha = json.loads((ARM_DIR / "receipt.json").read_text(encoding="utf-8"))["checkpoint_sha256"]
    ok = evals(ARM_ID, ARM_DIR / "final.pt", arm_sha)
    # General NLL (non-gating): fails on pre-ccecfa3 runs with an arch_config mismatch; log and skip if so.
    rescore = [PY, "-u", T64 / "val_rescore_v1.py", "--val-seed", "1996", "--val-seqs", "1024", "--device", "cuda",
               "--out", HERE / "fixed_val1996_n1024_ONP_vs_DPOs50.json", "--run-dir", ARM_DIR, "--run-dir", BASE_DIR]
    if not run("val_rescore", rescore, HERE / "fixed_val1996_n1024_ONP_vs_DPOs50.json"):
        say("val_rescore failed or arch_config mismatch: skipped, report MC600 factual as the NLL proxy")
    say(f"finished ok={ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
