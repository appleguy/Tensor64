# Sonnet task: W1 SIM v2.3 - fix the X5 and MoE terms that failed held-out, from tonight's captures only (2026-10-19 22:5x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Host-only: no console, cart, USB, serial or SD access; do not run
`scripts/run_*` or `scripts/sc64_*`. File scope: `codesign/tools/capacity_candidates_v1.py`,
`codesign/tools/test_capacity_candidates_v1.py`, new `codesign/tools/fit_sim_v23_terms.py` (+ test), new outputs under
`codesign/results/sim-v23-*` (that path is a symlink into the private tree; write there, never `git add` it). Two other workers are
building ROMs in `benchmarks/n64/heldout_*_v3` and `scripts/build_heldout_*_v3.py` at the same time; do not touch those.

## Why (MEASURED-PHYS held-out results; ledger 22:30, Q6 row in `2026-10-19_capacity_maximization_plan_v1.md`)
- X5 ping-pong (ROM 76db72d0, captures `/Volumes/NVM/Tensor64-Private/working/heldout_x5_pingpong_v2/captures/20261019_b24_s{1,2,3}/strict.json`):
  measured 843.5 ms/token, SIM 520.9 (+38%). Decomposition of the decoded token (s1): stage_sum 444.1 ms, unattributed 399.4 ms;
  the 6 per-layer transfers (1,131,008 B each, 76.6 ms at 14.76 MB/s) are exposed as: group cold start = full 76.6 ms wait, layers
  1-2 of a group = ~41.7 ms wait each (only one ~35 ms layer-pass overlaps), pass 1 reuses (no transfer) -> ~320 ms of wait. The SIM
  instead assumed each group transfer overlaps 1/n_groups of the token. The remaining ~79 ms is CPU work outside stages, the same in
  untraced prefill steps (so not logging): per transfer the ROM runs `data_cache_hit_writeback_invalidate(dst, 1.13 MB)` before the
  DMA and `data_cache_hit_invalidate` after (`benchmarks/n64/heldout_x5_pingpong_v2/main.c:262,311`) = 12 hit-op passes over 1.13 MB per
  token, plus `map_stream_layer`. Mechanism not yet proven (MoE's per-byte rate is ~3x lower); the v3 ROMs carry sub-timers.
- MoE v2.3 (ROM cddcd40e, captures `/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/captures/20261019_v23_r1p2_s{1,2,3}/strict.json`,
  score `.../heldout_c_moe_v1/score_v23.json`): ctrl 432.05, x3_moe8 461.2, x3_moe8_sd8 471.0, x4_moe32 466.8; SIM 439.5/521.5/528.6/530.0
  (-13%). The SIM priced slot-resident experts with the old stream-fixture coefficients plus `cpu_row_element_overhead` (51 ms) ->
  `expert_stream_cpu` 100.7 ms; measured expert CPU stages are ~37 ms and the measured MoE stage_sum is only +12.9 ms over ctrl
  (compute-matched: shared 512 + top-1 expert 512 = dense 1024). Router term is right (SIM 2.86 / 11.43 vs measured 2.86 / 11.44 ms).
  Measured per token: pi_wait 9.03 (x3) / 7.13 (x4) ms, unattributed minus pi_wait, router and SD ~4-5 ms.

## Do
1. `fit_sim_v23_terms.py`: read ONLY the six capture files above (+ ROM A's for the regression check below) and write
   `codesign/results/sim-v23-fit/terms.json` with, per session and median:
   - X5: decoded-token wait = sum of `decode_layer_boundaries[].wait_ticks`; `other_ms = total - stage_sum - wait - ctrl_unattributed`
     (ctrl of the same session); `maint_ms_per_byte_x5_hitops = other_ms / pi_bytes_per_token`; `stream_stage_slowdown_ms_per_byte =
     (stage_sum_x5 - stage_sum_ctrl) / pi_bytes_per_token`. Also report the prefill-step equivalent from `guest_usb.log` X5P progress
     lines (ticks at pass 16 and 112, 32-bit wrap) as a cross-check.
   - MoE: per case `other_ms = unattributed - pi_wait - router - sd - ctrl_unattributed` and `maint_ms_per_byte_moe_hitops =
     other_ms / pi_bytes_per_token`; median over x3/x4/x3sd.
   Label every value `SIM-FIT from MEASURED-PHYS <path>`.
2. `capacity_candidates_v1.py` (keep old behaviour reachable for the frozen predictions; new behaviour = default, schema bump to v2.3):
   a. Streamed core groups (`core_resident=False`): replace the `core_pi_wait` window formula with a small discrete-event schedule
      `_core_stream_schedule(...)`: one PI DMA in flight; transfer ms = bytes / PWD5_B_PER_MS; compute is one serial timeline of
      layer-passes in execution order (for g: for r in loops_per_group[g]: for l in layers_per_group), each layer-pass =
      (stage total - head) / passes, head at token end; issue/fence decisions only at poll points. Two policies:
      - `group_depth1` (the b24 ROM, read `heldout_x5_pingpong_v2/main.c` 258-335 to confirm): slots = layers_per_group; at
        group start issue layer 0; at a pass-0 layer start fence its DMA (exposed wait), then issue the next layer of the same group;
        no prefetch across groups or tokens.
      - `ring`: slots = layers_per_group + spare_slots; load queue = layers in first-use order across groups and tokens; load k uses
        slot k mod slots; a slot frees when its previous layer finishes its last pass in its group; poll points = every layer-pass
        start, right after a fence, and a token-end poll after the last layer-pass (before the head); at a poll issue the next load if
        PI is idle and its slot is free; fence at the pass-0 layer start if not complete.
      Simulate 3 warm tokens and report the last token's exposed wait, PI busy ms and idle gaps. Policy and spare slots come from a
      candidate extension (`core_stream_policy`, `core_spare_slots`), default `group_depth1` (what exists on hardware).
   b. Stream maintenance (CPU, never overlapped): `cache_maintenance` extension in {`hitops_x5path`, `hitops_moepath`,
      `cpu_read_ranges`}; ms = fitted per-byte coefficient x streamed bytes for the first two; for `cpu_read_ranges` (no pre-DMA op,
      post-fence hit-invalidate of only the CPU-read sub-ranges, ~8 KiB per X5 layer, ~0 for experts) ANALYTIC = lines x 4 cycles at
      93.75 MHz per transfer, label `ANALYTIC-FROZEN-PREDICTION`. Add stage slowdown = fitted per-byte x streamed bytes.
   c. MoE experts that are RDRAM slot-resident when computed (all current MoE candidates): price their compute with the SOL5 count
      model, not stream-fit coefficients: generalise `stage_counts` to a list of FFN branches per pass (shared f_s + top_k experts
      f_e), each branch contributing its matrices [(f,d),(f,d),(d,f)] to mac/rows/quant_elems and f to act_swiglu_elems, plus
      top_k x d act_resid_elems for the extra residual adds. Drop `cpu_row_element_overhead` for these experts (keep it only on
      the `streamed_ffn` family, unchanged).
   d. MoE PI exposed wait: event model with the v2.3 fence semantics (read `benchmarks/n64/heldout_c_moe_v1/moe_contract.c` and
      `main.c`: prefetch for token t+1 issued after layer l's last loop; one DMA in flight, issuing the next fences the pending one;
      loop-0 fence for a layer whose DMA is pending; no prefetch after the last generated token; first-token experts loaded by
      `t64_moe_prepare_first_token`: determine from the code whether that cost is inside the timed window and how the per-token
      averages are formed over `prompts x gen`). Expert transfer bytes per fetch from the plan. Protocol fields (prompts, gen)
      are inputs.
   e. Layout flag: every prediction row carries `layout_guard` = `required: scripts/check_icache_alias.py attention:lrintf must pass`
      and a `layout_risk_ms` hi-side of 67 if the build has no passing guard record.
3. In-sample reproduction (these are training data now, say so in the output): run the new SIM on the exact b24, v2.3 and ROM A plans
   (`codesign/results/heldout-x5-pred-v1`, `heldout-c-moe-pred-v1`, `heldout-rom-a-pred-v1` candidates) and write
   `codesign/results/sim-v23-insample/` with a table: case, measured median, old SIM, new SIM, residual. Expected: X5 cases within
   +-5%, MoE cases within +-5%, ROM A ctrl/X6/Engram-SD residuals unchanged within 0.5 points. If the MoE wait model cannot reproduce
   9.03/7.13 ms within 3 ms, keep the event model, add a fitted per-fetch residual term, and say so.
4. Held-out predictions for the v3 plans below: add the candidates and write `codesign/results/sim-v23-heldout-v3-pred/`
   (candidates.json, predictions.json, candidate_rows.md with every stage term and its label). Do not run anything on hardware.
5. Tests: extend `test_capacity_candidates_v1.py` (event model: b24 policy reproduces 2 x (76.6 + 2 x 41.7) ms within 3%;
   ring policy never has two DMAs in flight and never overwrites a slot before its last pass; MoE branch counts reduce to the dense
   counts when top_k=0). Run the full test file.
6. Git: `bash scripts/check_upstream_main_only.sh` first; shared checkout and index: `git add` only your files and
   `git commit -m "..." -- <paths>`; push to main. Receipt: `docs/research_notes/2026-10-19_sim_v23_terms_receipt_v1.md` (fitted
   values with paths, in-sample table, v3 prediction table, what you could not determine).

## v3 held-out plans (built in parallel by other workers; exact values)
Common: d 512, heads 8 / kv 2, vocab 8192, ctx 128, INT4 g64 weights, SOL5 cached_wait GEMV overlay, PI DOM1 LAT 5 / PWD 5 / PGS 15
/ RLS 1, PWD5 rate 14,763 B/ms.
- X5 v3 (protocol = b24: 127 prefill + 1 decoded token, 1 rep per session, 3 sessions; ctrl in the same ROM):
  `ctrl_resident` (3 layers x 4 loops, FFN 1024, resident); `x5g3` = 6 physical layers as 3 groups x 2 layers x 2 loops, FFN 1024,
  `group_depth1`, `hitops_x5path`; `x5g3_cr` = x5g3 with `cpu_read_ranges`; `x5g3_ring_cr` = x5g3 with `ring` (1 spare slot = 3
  slots) + `cpu_read_ranges`. Layer bytes as the b24 image (1,131,008 B unless the builder reports otherwise).
- MoE v3 (protocol: 2 prompts, 6 generated tokens each, 1 rep per session, 3 sessions; prev-token routing, v2.3 fence semantics):
  `ctrl_resident` (dense FFN 1024); `t2_moe8` = shared 512 + top-2 of 8 experts f_e 256, 2 slots per layer, `hitops_moepath`;
  `t2_moe8_cr` = t2_moe8 with `cpu_read_ranges`; `x3w_moe8` = shared 256 + top-1 of 8 experts f_e 768, 1 slot per layer,
  `hitops_moepath`. Expert bank bytes = INT4 codes + scales as in the v2.3 bank layout (the builder reports exact bytes; use
  3*d*f/2 + scales).
