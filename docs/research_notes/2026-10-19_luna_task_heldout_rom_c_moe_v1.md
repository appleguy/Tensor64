# Luna task: held-out plan ROM C - X3/X4 MoE with 3-slot expert reuse (2026-10-19 19:4x PDT)

Delegate task (Codex gpt-6-luna xhigh) from the T64 Co-design Lead (`t64-codesign`). Timebox ~90 min.

## Family
X3/X4 (W5 arms): resident shared FFN 512 (E_F_CFG 512) + per layer one top-1 expert FFN 512 (gate/up/down 512x512 INT4, ~0.42 MB
with scales) from 8 (X3) or 32 (X4) experts per layer, `route_mode per_layer`, `moe_route_source prev_token`, expert held across
all 4 loops. 3-slot schedule (ANALYTIC note in `2026-10-19_w5_codesign_proxy_specs_v1.md`): one held expert slot per layer; after
layer l's last use in the final loop, the router picks token t+1's layer-l expert and its PI prefetch into that slot starts, hidden
behind the rest of the token. Router: CPU scalar C GEMV d512 x E per layer per token (3 calls/token) + top-1, on the previous
token's layer-l hidden state; random router weights.

## Do
1. "Always fetch" timing mode: every token fetches a fresh expert for every layer even if the router repeats one (PI = 3 experts
   per token, matching the simulator's 1.25 MB/token); log the router's picks and how many fetches a reuse policy would have saved.
2. Cases in one ROM: `ctrl_resident` (SOL5 default resident path, random pack, FFN 1024), `x3_moe8`, `x4_moe32`,
   `x3_moe8_sd8` (plus 8 random SD sector reads per token at token start, serialized with PI: the reviewers' "MoE slot-reuse + SD"
   plan). Expert GEMVs use the streamed-bank CPU stage path of the stream probe (the simulator's calibrated bank cost).
3. Cart SDRAM: 32 x 3 experts ~ 40 MB; if it does not fit next to the ROM, reduce X4's bank count, keep the router at E=32, and
   say so (always-fetch timing does not depend on how many distinct banks exist).
4. Shared FFN 512 + expert 512 are separate GEMVs (no fusion); report the per-pass stage ticks for both.

## Common requirements (all three held-out plan tasks)
Purpose: W2(iii) held-out physical validation of the W1 simulator (`codesign/tools/capacity_candidates_v1.py`, terms updated
0deb92b). I freeze the simulator's prediction for your exact plan in a commit BEFORE the console run; you never need the SIM's ms
numbers. Build + host tests only: no console, cart, USB, serial or SD access (I run HIL under the SC64 lock).
1. Base. Timed resident path = the SOL5 default library: `video_cached_wait_build1` (439.815 ms/token MEASURED-PHYS; build
   manifest `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_pipeline_20261015/video_cached_wait_build1/manifest.json`;
   builder `scripts/build_sol5_pipeline_v1.py`; doc `docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`).
   Streamed weights: start from the accepted streamed-FFN probe (`scripts/build_sol5_stream_ffn_v1.py`,
   `benchmarks/n64/sol5_stream_ffn/`, capture `video_stream_run3`: resident control 416.488 ms, banks 1.59-6.34 MB/token, 97-99.7%
   overlap). Reuse its PI DMA path (the KSEG1-address bug noted in that doc is fixed there) and its CPU stages for streamed GEMVs.
2. Weights: deterministic random INT4 (+ scales) with fixed seeds; every decoded token's output vector (or CRC) is checked by a
   strict offline verifier against a host oracle of the same numerical contract. Same prompt/context protocol as the base
   (state the context length and prompt/gen tokens).
3. In-ROM A/B: the control case and each family case run in the SAME ROM/session, interleaved, >= 3 repetitions each. Record per
   case: ms per decoded token, per-stage ticks (same stage names as the base), PI bytes/token and measured PI MB/s, PI wait ticks,
   SD reads/token, RDRAM high-water (must stay <= 7,597,480 B; report it).
4. PI timing: PWD=5 fast DOM1 timing as in the stream probe. ROM 2 v1-v4 wrote the packed DOM1 word into LAT only (boot PWD,
   ~5.3 MB/s): write all DOM1 registers, read them back and log them once.
5. SD (where asked): `cart_card_rd_dram(buf, lba, 1u)` into a 16-byte-aligned RDRAM buffer, random LBAs inside the range the SD
   tail probe used (`benchmarks/n64/sd_tail_probe/`, read-only guard + geometry check copied from it). Never write to the SD card.
   SD data must not feed the oracle-checked vectors (checksum it and log the checksum).
6. Crash safety: `t64_crash_recovery_install();` first line of main; link crash_recovery.o + sc64aux.o; `--wrap=debug_assert_func_f`
   like the other ROM Makefiles (c6fea06).
7. Cart SDRAM layout: state every range (ROM code/data, banks/cores/experts); stay below cart_size 0x3FE0000 and clear of the
   ROM's own image and the save area.
8. Runner: extend `scripts/run_sol5_pipeline_v1_physical.py` (new schema dispatch) or add a sibling; it must use `sc64_session`,
   raise on guest CRASH (`wait_for_guest_save` GuestCrash, 0c6729c), keep sc64deployer stdin=PIPE (9a52012), session limit <= 1200 s,
   then run the strict verifier. Host tests for builder + verifier.
9. SIM plan file: write `codesign/tools/heldout_<family>_plan_v1.json` in the `--candidates` format of
   `codesign/tools/capacity_candidates_v1.py` (see `codesign/tools/w5_arms_candidates_v1.json`) with one entry per ROM case
   (control included) that describes exactly what the ROM executes (geometry, loops, FFN/expert widths, resident vs streamed,
   bytes/token, schedule, SD reads, head, context). Check that the tool accepts it. If the tool cannot express something the ROM
   does, list the gap in the receipt. Do NOT modify capacity_candidates_v1.py or the stage table.
10. Shared files: do not change `benchmarks/n64/kernels/*`, `benchmarks/n64/e2e_decoder_v1/*`, `benchmarks/n64/sol5_stream_ffn/*` or
   other ROMs' sources (two other workers build in parallel). Copy into your own directory when you need changes.
11. Toolchain: `N64_INST=/Users/tech/.local/share/n64-toolchain` (read-only; do not pass a resolve()d path: it has spaces).
12. Receipt `docs/research_notes/2026-10-19_heldout_<family>_build_receipt_v1.md`: what each case executes, layout, ROM sha256,
   build dir, exact HIL command, host-test output, known deviations from the trained architecture.
13. Git: `bash scripts/check_upstream_main_only.sh` first; `git add` new files, then `git commit -m "..." -- <your paths>` (shared
   index with other workers; never a plain `git commit`); push. Then write the zd result.json with commits, ROM sha256(s), build
   dir, HIL command and a <= 800-char summary. Receipt to me is authorized via that file only (no herdr message, no selector).
   If blocked (a needed shared-file change, RDRAM over budget, a kernel shape the RSP code cannot run), stop and report in result.json.
