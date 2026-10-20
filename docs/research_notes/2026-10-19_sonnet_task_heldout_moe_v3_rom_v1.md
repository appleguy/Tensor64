# Sonnet task: held-out MoE v3 ROM - top-2 small experts, wide expert, cheap cache maintenance (2026-10-19 22:5x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Build + host tests only: no console, cart, USB, serial or SD access;
do not run `scripts/run_*` or `scripts/sc64_*` (I run the console under the SC64 lock). Purpose: a NEW held-out geometry for the
fixed simulator (another worker is changing `codesign/tools/capacity_candidates_v1.py`; do not touch it). Start from the accepted
v2.3 path: `benchmarks/n64/heldout_c_moe_v1/` (main.c, moe_contract.[ch], host_reference.c), `scripts/build_heldout_c_moe_v1.py`,
`scripts/run_heldout_c_moe_v1_physical.py`, `experiments/t64_quality/verify_heldout_c_moe_v1.py` + `test_heldout_c_moe_v1.py`,
receipt `docs/research_notes/2026-10-19_heldout_c_moe_build_receipt_v1.md` (v2.3 section). Copy to `heldout_moe_v3` names; leave
v1/v2.x files unchanged. Keep everything v2.3 fixed: cached_wait GEMV overlay, link order, I-cache alias check, boot SD init,
fail-fast named steps, crash recovery, D-cache handling of headers.

## Evidence (MEASURED-PHYS v2.3 s1-s3, `/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/score_v23.json`)
ctrl 432.05, x3_moe8 461.2, x4_moe32 466.8, x3_moe8_sd8 471.0 ms/token; router 2.86 / 11.44 ms; pi_wait 9.03 / 7.13 ms/token;
per fetch the ROM runs `data_cache_hit_writeback_invalidate` (pre-DMA) and `data_cache_hit_invalidate` (after the fence) over the
whole 417,792 B bank (`main.c:85-86`).

## Cases (one ROM; protocol: 2 prompts, 6 generated tokens each (was 3), 1 rep per session; sessions run by me)
1. `ctrl_resident`: dense FFN 1024, unchanged.
2. `t2_moe8`: shared FFN 512 + top-2 of 8 routed experts, f_e 256 (compute-matched to 1024), prev-token routing exactly like v2.3
   (prefetch for token t+1 issued after layer l's last loop; one DMA in flight; issuing the next fences the pending one; loop-0
   fence), 2 slots per layer, router picks the 2 best scores (ties by lower index), output x += shared_down + down_e1 + down_e2
   (unweighted, as v2.3). v2.3 cache calls.
3. `t2_moe8_cr`: t2_moe8 with cheap cache maintenance: no per-fetch pre-DMA op (one `data_cache_hit_writeback_invalidate` over all
   slots at allocation, outside timing); after each fence `data_cache_hit_invalidate` only over byte ranges the CPU reads from the
   slot. Audit all CPU reads of slot memory (expert_mat users, epilogue/quant code reading scales or codes) and list them; if none,
   no post-fence op.
4. `x3w_moe8`: shared FFN 256 + top-1 of 8 experts f_e 768 (compute-matched), 1 slot per layer, v2.3 cache calls. Its bank is
   ~1.5x v2.3's, so its transfer is longer than one layer-pass: expect exposed wait.
Random weights, routers and prompts from the existing generator/seed scheme; the host oracle must reproduce every decoded token and
logits CRC for every case (bit-exact, all 2 x 6 tokens).

## Instrumentation
Per decoded token (buffered in RAM, printed after the timed window): fence wait ticks, PI issue-to-fence ticks, pre-DMA cache-op
ticks, post-fence cache-op ticks, router ticks, fetches, whether the token's experts came from `prepare_first_token` or prefetch.
Keep the SOL5 stage accounting and the existing summary fields; per-token means over all decoded tokens as v2.3 does, plus the
same means over prefetched tokens only.

## Guards
- RDRAM high-water per case < 7,597,480 B (report); x3w adds ~0.55 MB of slots over v2.3.
- `scripts/check_icache_alias.py --pair attention:lrintf` must pass; record `scripts/audit_icache_hotset.py` output.
- Session fit: estimate from v2.3 timings and keep a session < 900 s (the runner cap is 1200 s).
- Expert bank bytes per case reported exactly (codes + scales layout as v2.3).

## Deliverables
Builder `scripts/build_heldout_moe_v3.py`, sources `benchmarks/n64/heldout_moe_v3/`, runner, verifier (strict: bit-exact, fetch counts
= plan, max one DMA in flight, all 4 cases), tests incl. a top-2 routing/slot test. Build `--reps 1 --prompts 2 --gen 6` into
`/Volumes/NVM/Tensor64-Private/working/heldout_moe_v3/build_v3_r1p2g6`. Receipt
`docs/research_notes/2026-10-19_heldout_moe_v3_build_receipt_v1.md`: commits, ROM sha256, bank bytes, slot layout, CPU-read audit,
alias check, RDRAM per case, session-time estimate, test output, exact HIL command (`--output .../heldout_moe_v3/captures/<session>`).
Git: `bash scripts/check_upstream_main_only.sh` first; shared checkout and index: `git add` only your files,
`git commit -m "..." -- <paths>`, never `git add -A`; push to main; commit sources before building; verify the STAGED copies in the
build dir (builders pin files to 8e73370: telemetry and crash recovery must be the live versions).
