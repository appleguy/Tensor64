Done: review_checkpoint.sh built and proven end to end on M5; 81bf07a6 baseline pack + D512 250M dry-run pack exist; 1B pod hand-off written. D640 packs are blocked on a 512-wide G3 integer path (see Open).
Commit: 967a4b81 (pipeline 0c5ce568..967a4b81)

## Packs (/Volumes/NVM/Tensor64-Private/results/b-913l8-retro/)
| pack | cooldown | fixed95 | panel391 | heldout200 (nats/token; bits/byte) |
|---|---|---|---|---|
| review-81bf07a6/answers.md | none | 3.952 | 3.414 | 3.697; 1.416 |
| review-250M/answers.md (D512 ckpt_step_1908) | dry run: 4 MPS updates, init mode | 4.112 | 3.643 | 3.895; 1.482 |

- Scorer check: 81bf07a6 heldout200 = 3.6972 vs 3.6970 in b-913l3-cond-gap (arm64 vs x86 fp64).
- The 250M number is a pipeline proof, not a quality read: hold-phase weights plus 4 fresh-AdamW updates near peak LR.
- Both packs: 95/95 answers hit the cap (no EOS), as for 81bf07a6 before SFT.

## Pipeline (this dir)
- review_checkpoint.sh: cooldown (pod by default; COOLDOWN_ON=host = MPS/GPU) -> export_ckpt.py (export_g3_checkpoint.export, profile pins) -> cg_run_b.sh (panel391 + fixed95; heldout200 = their 95 + 105 subset) -> review_pack.py answers (t75 host twin of t75_sampler.c, caps 64/96) -> answers.md. Also BRANCH=anneal and the posttrain.sh hook.
- cooldown.sh: shared by host and pod. A resumable latest.pt resumes with the WSD fraction pinned so decay starts at its own step (1B: 1145 updates, 4e-4 at step 7632 down to 4.03e-5). A model-only ckpt runs init mode.
- pod_cooldown.sh: t64pod kind "experiment" (Secure 4090; source 6748f8c8 plus the canary's uncommitted trainer files as overlay). No-spend pin and quote pass: 4090 EUR-IS-2 $0.89/h, worst case $2.60 at C=4.
- review_pack.py compare: N-way compare.md (bits/byte, DCLM-dev slot, all answers, --gain decision lines).
- archive_ckpts.sh: D640 ckpt_step_*.pt -> NVM d640-ckpts/ with sha256 check (waiter running for step 1908).
- Profiles: hosts/{m5max,wrx80}{,-d640}.env. Speed on M5: export 1 min, score ~25 min, answers 1-2 h (CPU fp64, shared box).

## 1B hand-off (Mac Pro, R=<repo>/experiments/g2b_sft_design/retro_run/review, P=/Volumes/NVM/Tensor64-Private/results/b-913l8-retro)
1. D640 freeze, without pausing: `ssh wrx80 bash -s 7632 1B copy d640 < $R/pause_live.sh` -> /srv/wNVM/AI_Agent_Runtime/t64-review-frozen/pre-1B-d640.pt
2. D640 plain + anneal on pods (watcher first, per t64pod/README):
   `cd $R && for b in "" anneal; do BRANCH=$b REVIEW_HOST=m5max HOST_PROFILE=m5max-d640 POD_EXECUTE=1 WATCH_CMD='<watcher>' ./review_checkpoint.sh wrx80:/srv/wNVM/AI_Agent_Runtime/t64-review-frozen/pre-1B-d640.pt 1B; done`
3. D512 (W680, the same step from t64-d512-w680): `BRANCH=$b REVIEW_HOST=m5max POD_EXECUTE=1 WATCH_CMD='<watcher>' ./review_checkpoint.sh w680:<save>/latest.pt 1B`
4. `python3 $R/review_pack.py compare --dir "D512 plain=$P/review-1B" --dir "D512 anneal=$P/review-1B/anneal" --dir "D640 plain=$P/review-1B/d640" --dir "D640 anneal=$P/review-1B/d640/anneal" --dir "D512 plain 250M=$P/review-250M" --gain "D512 anneal:D512 plain" --gain "D640 anneal:D640 plain" --gain "D512 plain:D512 plain 250M" --tokens 1B --seen "D512 2.87B prior + 1B; D640 1B from scratch" --out $P/review-1B/compare.md`
5. No GPU2 fallback: the owner wants the main run never paused. The M5 MPS rate (3.5k tok/s) is too slow for 1145 updates.

## Open
- D640 scoring and answers: codesign/numerics_v1/shared_qat_integration.shared_c_qat raises "G3 engram epilogue requires ... 512-wide" on a D640 random-init checkpoint. D640 export works (canonical b5817f41). This needs a 640-wide G3 path, or the lead's choice of a float-QAT scorer for both runs.
- Pod launch needs the independent watcher (WATCH_CMD). The README recipe is for the Windows-era WRX80; WRX80 Linux does not mount the Mac's runpod state.
- Anneal inputs missing: pod-inputs{,-d640}/mix-anneal plus anneal_weights, and the profiles' ANNEAL_MIX/ANNEAL_WEIGHTS (P2 chat + cleaned Nemotron answers from tok-sonnet). DCLM-dev set and its scorer are missing too (compare reads DIR/dclm_dev.json).
