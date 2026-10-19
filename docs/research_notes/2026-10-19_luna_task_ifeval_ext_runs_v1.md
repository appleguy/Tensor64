# Luna task: IFEval-ext x 5 seeds for existing IF arms on the 3090 + lite+ext CIs (2026-10-19)

Delegate task (Codex gpt-6-luna xhigh) from the T64 Lead (Herdr session `claude`, pane `w1:p5`). Follows
`2026-10-19_ifeval_ext_ci_receipt_v1.md` (ledger 04:25). Goal: every existing IF arm graded on lite-120 + ext-197 = 317 prompts
x 5 seeds with prompt-bootstrap CIs. Stop and report on anything unexpected.

## GPU and launch rules (binding)
- Use ONLY the RTX 3090 on WRX80 (the WRX80 Lead released it 04:35; the T64 Lead told them you use it). Set
  `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=<3090 index>`; confirm with `nvidia-smi` (name RTX 3090, < 1 GB used)
  before the first run and confirm in the first run's log that torch sees one RTX 3090. Never touch cuda 0/1 (L256 trains on 0;
  the queue owns 0 and 1).
- Do NOT use the queue (no append, no lanes). Run the eval script directly, one run at a time, through a launcher .py (arg list
  via `subprocess.run(list, shell=False)`; PowerShell mangles JSON/quotes), launched over ssh with the queue's PYTHON
  (`E:\Tensor64\corpus-cache\tools\english_facts_venv\Scripts\python.exe`), cwd `T:\z-scratch\t64q1\repo` (at ff807cc or later,
  `git pull --ff-only` only if clean).
- Build each command with the queue's own `command()` on a temporary `VARIANT_EVAL` entry
  `{"of": <train job>, "decoding": "ifeval_lite", "seed": S, "fixture": "ext"}` (and without `fixture` for the lite reseeds below),
  so outdir naming and args equal what the queue will use later. Write outputs to that `eval_dir()`; if it already exists, skip
  that run and report it.
- If the WRX80 Lead or owner asks for the 3090 back: finish the current run, stop, report.

## Runs
- ext, seeds 1996-2000 (25 runs): SFT arms L97g, L97i, L97j, L97k, L97l (their queue train-job ids are in waves 21b/27/28;
  checkpoint = the queue's `eval_ckpt()` for that id).
- ext, seeds 1996-2000 (10 runs): bases L231_lead_3p5b_refined_v3 and L255_ev3_2p8b_knowledge_int4_1p5x_wsd (exact ids from the
  queue state).
- lite reseeds 1997-2000 for the two bases (8 runs), so bases have 5 seeds on both fixtures.
- Check each receipt: n_prompts 197 (ext) / 120 (lite), fixture_sha256 = sha of the fixture, checkpoint sha = the checkpoint's.

## Grade
Copy all generations+receipts (lite seeds from the earlier copy in
`/Volumes/NVM/Tensor64-Private/working/t64q1/ifeval_ci_20261019/` plus the new runs) to the Mac under that dir. Run
`experiments/t64_quality/ifeval_bootstrap_ci_v1.py` per arm on (a) ext alone and (b) lite+ext pooled (317 prompts; prompt ids
IFL-/IFX- are distinct). If the grader cannot pool two fixtures, add that (smallest change + a test; tests with
`/opt/anaconda3/bin/python3 -m pytest -q` from repo root, no -I). Same bootstrap settings (10,000, seed 20261019), all arm pairs.

## Receipt and stop
`docs/research_notes/2026-10-19_ifeval_ext_runs_receipt_v1.md`: numbers only (per-arm prompt/instruction-strict means + CIs on
ext and on lite+ext, paired diffs, seed spreads, run count, GPU, wall time per run). Commit (+ any grader change) and push;
nothing under Tensor64-Private in git. Prompt the Lead once:
`herdr --session claude agent prompt w1:p5 "[peer luna-ifxrun via herdr; not the owner] receipt <hash> <one line>"`, then stop.

## Never touch
cuda 0/1, the queue and its state, L256, other evals/runs on T: (read-only), llama-server/z-voice processes, the fixtures,
checker semantics. Nothing under `~`.
