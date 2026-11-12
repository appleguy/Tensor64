# G3 attention CPU run-ahead, depth-4 opt-in: hardware-seat ABBA

**Coding lane MUST NOT run `--execute`.** Do not touch SC64, the console, WRX80, flash, SD contents, or model servers here. This runbook is for a separately authorized hardware owner. Keep the complete 128-output T75 stream and measured resource counters. The tested alternative to item 42's RSP-resident attention leaves KeyDot, ValueDot, `e_expf`, `lrintf` and FP32 evaluation order unchanged.

## Control and treatment

- **A**, `lever4/rom-off/g5l2/x5v6_g5l2.z64`: same T75 guarded sustained physical configuration, **no run-ahead flag**, legacy two-head K queue. Manifest has no `attention_runahead_depth` field.
- **B**, `lever4/rom-on/g5l2/x5v6_g5l2.z64`: identical geometry, SD/extents, T75 prompts, PI mode and kernel assembly; sole scheduling opt-in `--g3-attention-runahead 4` plus 64-byte alignment of the pre-existing per-head wcode block.
- `ROM_LOCK.json` holds full immutable SHA-256 and size for each ROM. The runner independently hashes each ROM and checks its manifest and flag before opening any hardware interfaces. Control and treatment must use the same physical bank at the pinned SHA and the same expected T75 stream.
- Default remains **off**, including guarded physical mode. Do not compare against a control with changed assets, router, PI baseline, or ring geometry. Do not enable this flag together with fused halves, kbank1024, probes or FPGA profiler.

## Local preflight and source/test reproduction (safe; no console)

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
python3 -m unittest -v codesign.binding_chain_750.lever4.test_runahead
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python3 -m unittest -v codesign.binding_chain_750.lever4.test_tick_graph
python3 benchmarks/n64/g3_champ16k_runtime_v1/test_sustained_staging.py
./codesign/binding_chain_750/lever4/run_host_pair.sh
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python3 -m codesign.binding_chain_750.lever4.tick_sweep
python3 codesign/binding_chain_750/lever4/run_abba_physical.py \
  --output-root /Volumes/NVM/Tensor64-Private/working/b-7bk-lever4-new-plan-only
```

Build inputs and opt-in flags are pinned by `lever4/build_pair.sh`. It refuses to overwrite an existing output root. Use fresh roots/archives rather than running that script over a completed candidate. `run_host_pair.sh` checks both 128-line host replay receipts against the private T75 expected stream. **Host CPU reference equivalence and native queue mock are not physical RSP exactness.**

## Hardware seat only (no coding-lane execution)

Choose a **fresh**, nonexisting output root for each ABBA session. First run the command above without `--execute`. In the hardware owner's existing approved access window, and only after passing every preflight SHA, run:

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
python3 codesign/binding_chain_750/lever4/run_abba_physical.py \
  --output-root /Volumes/NVM/Tensor64-Private/working/b-7bk-lever4-abba1 \
  --execute
```

The script takes one outer `sc64_session` with nested sustained runs and teardown park, preserving lock ownership. Order **A1, B1, B2, A2**; capture each run's `result.json` and `telemetry.txt`, and the combined `ABBA_SUMMARY.json`. Stop immediately on failed CRC/guard, wrong bank/ROM SHA, timeout, memory guard or error. Each arm must give **128/128 exact T75 selected IDs and CRCs**, **255/255 heap/stack guards**, stable bank/extents, no RSP/SP-DMA/PI fault, and sampled RDRAM high-water under the active 8,357,228-B guard limit. If the observed sampler/CRC gate does not pass, the candidate fails regardless of time.

Compute means from `total_ticks` for all 128 records, with `46,875,000` CP0 Count ticks/s, not from rounded per-stage summaries. Report each run's mean/median, A1↔A2 drift, B1↔B2 drift, B-versus-bracketed-A change, RDRAM high-water, exactness, and the measured PI/RSP/SP-DMA busy or blocked counters with their exact definitions. Report unavailable exclusive utilization as **unavailable** rather than mistaking PI windows or `rspq` wait spans for occupancy. Repeat with an **independent** ABBA session before adoption. If the A drift matches the B effect, no speedup is established.

The previous physical baseline was **783.774520 ms/token**, so 750 ms needs a **33.774520 ms/token** reduction on comparable hardware. Tick depth-4 only redistributes K-wait to the final V fence in the modeled RSP-dominant case; it predicts **no justified end-to-end improvement** without the physical split. The current instrumented 795.4-ms timeline's 419.3-ms GEMV gaps were not apportioned to exclusive CPU softmax versus attention RSP service. Do not claim that all gaps are addressable.

## Ownership and numerical contract

One head K output occupies **1,024 B** in the `uint16_t *raw` scratch (`E_CTX * 2` halfwords, each half output 512 B). Invalidate exactly the existing **1,024 B** after its own K fence, never 512 B. K(h+N) can run while CPU finishes scalar softmax h; value commands use separately aligned 256-B/head halves in `g3_val_first`/`g3_val_second`, and 512-B/head wcodes in the aligned state. CPU writes and flushes each wcode head fully before submitting its two V commands. The final fence completes all pending V jobs before either output buffer is invalidated/unpacked. Per-head `vdots` are reduced in order with the same int64 overflow guard; no re-association of FP32 operations. No independent next-layer norm or routing work can be hoisted safely before attention and O projection/residual finish; SD prefetch/previous-token routing already have upstream ownership. This deliberate boundary preserves exactness.

Linker map for the paired candidates shows **0 new head scratch bytes**, `state` +32 B and 32 B additional alignment placement, hence **+64 B `.bss`**. The legacy manifest's ~6,820,256-B static RDRAM estimate is not the sampled high-water. Baseline guard headroom is 777,644 B (not a proof of candidate fit). Accept only after actual console guard and RDRAM check.

**Single next step:** authorized hardware seat conducts two independent depth-4 A/B/B/A physical sessions and returns exact IDs/CRCs, all guards, RDRAM high-water, disjoint resource counters and ms/token for the competing item-42 decision.
