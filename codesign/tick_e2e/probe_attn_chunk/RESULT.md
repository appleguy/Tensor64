CHANGED: Fixed item-39 attention RSPQ `gp` corruption by using `a3`; added clock-free mailbox/DMA bisect ROM; gated FPGA arm, stop, and capture on PI idle with bounded waits, explicit SKIPs, and a four-record cap; kept both probe flags opt-in.
VERIFIED: 3/3 new ROM builds, each 128/128 host T75 IDs+CRCs exact (SHA-256 b897aa0165ea44a7...); 10/10 probe tests and sustained staging pass; default-off control byte-identical at the original build path with pinned historical provenance (SHA-256 7abd97423b9f52f7b64499ecc7c7b7ec369e67e19e7b655985b52b001f71b270).
ROMS: attention-bisect `1947ddc63f2881f3e6324e6642f82c1b53087b7a392419fe4a55f4121a5af869`; attention-fixed `8b45d8a3fca234f304a9b5353b8182dff2439b969d25e14c4c5c68a17ec3769f`; fpga-fixed `daae81cacb781e0d6d2d8dfbfaab4ed4e14a52d3c0bb1b05d43ab52d73e61b34` (all `g5l2/x5v6_g5l2.z64`, relative to this directory).
MEASURED: Attention RSP IMEM 2640/4096 B (64.453%), DMEM 3376/4096 B (82.422%); FPGA RSP IMEM 2336/4096 B (57.031%), DMEM 3376/4096 B (82.422%); previous physical control 783.774520 ms/token with PI-window 91.399%. New physical ms/token, RSP-exclusive utilization, and FPGA capture validity remain unmeasured without console runs.
NEXT: Hardware owner runs one SC64 session in RUNBOOK.md order (clock-free bisect, fixed attention, fixed FPGA) with already-verified bank/bitstream; stop on failure, collect T75/guards and real PI records without flashing.

## Scope and failure diagnosis

Beads b-7bk.8.8 and b-7bk.14. One source builder at `scripts/build_g3_stream_decoder_v1.py`, plus this probe directory. Existing unrelated dirty paths were not touched. Concurrent stack-paint changes appeared in the shared builder while this task was running; only our three attention/stub hunks will be staged and committed, since `git commit -o --` on the whole builder path would inadvertently include another lane’s edits. The SC64 was not contacted, flashed, or run by this coding lane; no model servers were launched. New ROMs are generated artifacts retained locally under the probe directory (ignored by `.gitignore`, not part of the small source commit).

**Attention root cause.** Previous attention ROM `0fc68500` fails at the first token in two physical captures (`b-7bk-attn-a1`, `b-7bk-attn-a2`): `ERROR,X5_STEP,step=sustained_step,pos=0,rc=-1,pending=0,done=1,sd_failed=0,jobs=1`. A passing control `e79a90fa` on the same hardware isolates this to the probe. The instrumented RSP overlay wrote `move gp,a3` at entry to *every* Key/Value command. `gp` is reserved for the RSPQ command-buffer pointer, so this destroyed live queue state even before the first sampled token. `stage_probe.py` now directly reads argument `a3` for gating, recorded command word, and 24-bit mailbox target; no `gp` writes. The bisect variant substitutes zero timestamps for all four `COP0_DP_CLOCK` reads, preserving the exact argument, mailbox and result-DMA path. If bisect passes and the fixed attention ROM fails, DP-clock hardware remains the isolating suspect, not a proven fix.

**FPGA root cause.** Previous FPGA ROM `0a4bfe24` physically achieved T75 128/128 and guards 255/255 (high-water 7,590,464 B), but all 64 profiler samples failed: `state=3` arm rejected, or `state=2` bogus raw `records=122..546`, exceeding the hardware cap of 4. The independent arm-under-load console probe (see `ARM_UNDER_LOAD.md`) showed an MMIO arm write *during* raw PI DMA leaves status `0x0000`; arming at idle succeeds with `0x0002` and remains armed through DMA. The fix checks PI busy bits before arm, stop, and readback; an idle timeout or failed arm/stop is marked skipped. Capture records are limited to 4, invalid raw counts or status are skipped without emitting fake META/REC, and the parser checks SKIP/armed summary consistency. This is fail-closed, and physical capture remains to be proven.

## Exact local verification

From `/Volumes/NVM/AI_Coding_Projects/Tensor64`:

```sh
python3 -m unittest -v codesign.tick_e2e.probe_attn_chunk.test_probe
python3 benchmarks/n64/g3_champ16k_runtime_v1/test_sustained_staging.py
cmp codesign/tick_e2e/probe_attn_chunk/control-before-probes/g5l2/x5v6_g5l2.z64 codesign/tick_e2e/probe_attn_chunk/control/g5l2/x5v6_g5l2.z64
for kind in attention-bisect attention-fixed fpga-fixed; do
  cmp "codesign/tick_e2e/probe_attn_chunk/$kind-host-t75.txt" /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt || exit 1
done
shasum -a 256 codesign/tick_e2e/probe_attn_chunk/{attention-bisect,attention-fixed,fpga-fixed}/g5l2/x5v6_g5l2.z64
git diff --check
```

To reproduce the host T75 check from the retained builds (no console):

```sh
P=/Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/tick_e2e/probe_attn_chunk
S=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom
for kind in attention-bisect attention-fixed fpga-fixed; do
  ( cd "$P/$kind/g5l2" && T64_G3_ASSETS="$PWD/build/obj/fsroot" \
      ./build/host_engram_replay_f704_g5r2 oracle/weights_full.bin oracle/prompts.bin \
      engram_kv_fused.bin engram_norms.bin "$S/exp-e1/sol11_bank.bin" \
      oracle/moe_experts.bin > "$P/$kind-host-t75.txt" ) || exit 1
  cmp "$P/$kind-host-t75.txt" "$S/expected-t75.txt" || exit 1
done
```

All three host T75 outputs are **128 rows**, byte-identical to each other and the independent expected stream (`b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd`). Builds use the same SFT-A trained export, checkpoint, architecture, bank extents, `--ctx 256 --g3-sustained --g3-physical --text-pad 4096 --moe-gap 4:1786048 --allow-dirty`, the pinned 128-token chat prompt, and exactly one probe variant: `--g3-attn-chunk-probe --g3-attn-chunk-stub` (bisect), `--g3-attn-chunk-probe` (fixed), or `--g3-fpga-prof` (FPGA). Generated build logs are named `attention-bisect-build.log`, `attention-fixed-build.log`, `fpga-fixed-build.log` in this directory. The uninstrumented control was rebuilt with the original `pin-source-sha/git` revision-stamp shim at its **original `control/` output path**: builds made at different absolute paths change ELF/link layout and therefore ROM bytes, even when `rom_build_id` matches.

## Measurement boundary and console handoff

Measured linked RSP budgets are below the 4096-B hardware caps (values above). FPGA fixed ROM has the same unmodified attention RSP as control; the FPGA probe is on the CPU/PI side. Previous physical 783.774520 ms/token is a historical passing control, **not** a newly measured fixed-ROM latency. No new physical attention DP-clock rate, stage duration, RSP occupancy, profiler window count, or instrumentation overhead can be claimed until the SC64 owner tests these ROMs. PI-window 91.399% is a previous baseline metric, not CPU or RSP utilization.

See `RUNBOOK.md` for the **literal**, ordered console commands and known bank SHA, expected stream, bitstream requirement, capture paths, and subsequent second fixed-attention held-out capture. For DP-clock calibration replace `MEASURED_DP_HZ` only with a physically verified bridge rate; the first zero-clock bisect run must never be used in a fit. Reject changes to Tick prices until physical null-bracket, DMA-overlap bounds, source-placement perturbation, 255/255 guards, 128/128 CRCs, and performance null-controls have passed.
