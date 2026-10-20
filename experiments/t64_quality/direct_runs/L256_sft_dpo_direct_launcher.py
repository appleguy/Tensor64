"""IF pipeline transfer to the new base L256 (ledger 2026-10-19 20:50 + 22:10), run DIRECTLY on the RTX 3090 (GPU 2, WRX80
Lead GO 23:2x). Steps: (1) L97p = wave31 ifc12 c96 e1 SFT (70 steps, same data/pin/argv as L97m via the queue's own
sft_command) on L256; (2) DPOoff_L97p_lr5e-6_s50 = the adopted DPO s50 recipe (same pairs, beta 0.1, lr 5e-6, warmup 100,
max-steps 50) on L97p; (3) per arm: IFEval lite x5, ext x5, IFP x5 (seeds 1996-2000) + MC600 factual likelihood.
Rule (pre-registered 2026-10-19 23:30, before any run): the L256 pipeline (DPO-L97p s50) replaces DPO s50 as the IF best iff, paired
vs DPO s50 on L97n: IFP prompt-strict diff CI includes or exceeds 0 AND MC600 chat acc_norm diff CI includes or exceeds 0 AND pooled
clean EOS >= .98 AND median tokens <= 80 AND at least one of the two point estimates is better. Resumable (receipt markers).
Outputs runs\\longq_L97p_*_20261013, runs\\direct_DPOoff_L97p_lr5e-6_s50, evals\\direct_<arm>_*. Log: HERE\\launcher.log."""
from __future__ import annotations
import datetime, hashlib, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(r"T:\z-scratch\t64q1"); REPO = ROOT / "repo"; T64 = REPO / "experiments" / "t64_quality"
HERE = ROOT / "direct" / "L256_sft_dpo"
sys.path.insert(0, str(REPO))
from experiments.t64_quality import queue_english_facts_long_wrx80_v2 as queue  # noqa: E402

PY = r"E:\Tensor64\corpus-cache\tools\english_facts_venv\Scripts\python.exe"
TOK = r"E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\tokenizer.json"
SFT_ID = "L97p_ifc12_c96_e1_on_L256"
DPO_ID = "DPOoff_L97p_lr5e-6_s50"
PAIRS = ROOT / "dpo_ifc12_20261019" / "teacher_pairs_ifc12_train.jsonl"
PAIRS_SHA = "7598b5bf0e3a7de9d3b2ef6f09fec073310c8aa71dc325589b0ec4a714d89b28"
FIXTURES = {"lite": None, "ext": T64 / "ifeval_en_ext_v1.jsonl", "ifp": T64 / "ifeval_en_paraphrase_v1.jsonl"}
SEEDS = [1996, 1997, 1998, 1999, 2000]
ENV = os.environ.copy()
ENV.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "2", "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": str(REPO)})
# Same SFT spec as L97m (wave31), base swapped to L256.
queue.SFT_JOBS[SFT_ID] = {"base": "L256_g1_10b_knowledge_int4_1p5x_wsd", "steps": 70,
                          "data_dir": "data_sft_english_screened_ifc12_c96",
                          "data_manifest_sha256": "c72c94c1bc72f01ceb8edcaabadc7c8e364fb9634f640c90ea6c62a7c01fadf4"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def say(msg):
    with (HERE / "launcher.log").open("a", encoding="utf-8") as log:
        log.write(f"[launcher {datetime.datetime.now().isoformat()}] {msg}\n")


def run(name, argv, done_marker: Path):
    if done_marker.is_file():
        say(f"skip {name} (done: {done_marker})"); return True
    say(f"start {name} argv={json.dumps([str(a) for a in argv])}")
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
    HERE.mkdir(parents=True, exist_ok=True)
    if sha(PAIRS) != PAIRS_SHA:
        raise SystemExit("pairs SHA mismatch")
    sft_dir = queue.run_dir(SFT_ID)
    # train_sft_v5 writes only sft_receipt.json; the queue's own receipt() builds the receipt.json the DPO step and evals need.
    if not (sft_dir / "receipt.json").is_file() and (sft_dir / "sft_receipt.json").is_file() and (sft_dir / "final.pt").is_file():
        queue.receipt({"run": SFT_ID, "kind": "train"})
    if not run("sft", queue.sft_command(SFT_ID), sft_dir / "receipt.json"):
        say("finished ok=False (SFT failed)"); sys.exit(1)
    if not (sft_dir / "receipt.json").is_file():
        queue.receipt({"run": SFT_ID, "kind": "train"})
    sft_rc = json.loads((sft_dir / "receipt.json").read_text(encoding="utf-8"))
    sft_sha = sft_rc.get("checkpoint_sha256") or sft_rc.get("final_checkpoint_sha256")
    ok = evals(SFT_ID, sft_dir / "final.pt", sft_sha)
    dpo_dir = ROOT / "runs" / f"direct_{DPO_ID}"
    if run("dpo", [PY, "-u", T64 / "train_dpo_v1_from_sft_v1.py", "--base-checkpoint", sft_dir / "final.pt",
                   "--base-sha256", sft_sha, "--base-receipt", sft_dir / "receipt.json", "--pairs", PAIRS,
                   "--pairs-sha256", PAIRS_SHA, "--save-dir", dpo_dir, "--tokenizer", TOK, "--beta", "0.1",
                   "--lr", "5e-6", "--max-steps", "50", "--epochs", "1.0", "--batch-size", "8", "--warmup", "100",
                   "--device", "cuda"], dpo_dir / "receipt.json"):
        r = json.loads((dpo_dir / "receipt.json").read_text(encoding="utf-8"))
        ok &= evals(DPO_ID, dpo_dir / "final.pt", r["checkpoint_sha256"])
    else:
        ok = False
    say(f"finished ok={ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
