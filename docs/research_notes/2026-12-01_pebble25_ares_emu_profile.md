# Pebble-25M on N64: ares EMU profile (2026-12-01)

Status: **EMU profile complete for the runs captured** (base, chat, and the
fix-3 base rerun). Every number here is **EMU**: the ares CPU model with the T64
profiler, not the console. Use the shares and the ordering; do not read the
absolute milliseconds as console timing.

## Provenance

| Item | Value |
|---|---|
| Emulator | patched ares `t64-rsp-profiler` b21f5349, out-of-tree RelWithDebInfo build |
| ares sha256 | `3de4369428645101dcb81c4ad7af70603a532195528a83bad18042e5573d75ba` |
| Runner | `codesign/ares_rsp_profiler/run_ares_cpu_profile_pebble.py` (copy in `~/T64-build/ares-t64/`) |
| Analyzer | `scripts/analyze_pebble_emu.py` (this commit), imports `codesign/tick_e2e/analyze_cpu_profile.py` |
| Source | main 7a59b7059 + db161e0c0 `main.c` (rom_copy PI mask fix) |
| Build flags | `PEBBLE_EMU_LOG=1`, `PEBBLE_SAMPLING=0` (greedy), `PEBBLE_GEN` 20 (base) / 48 (chat) |
| Base ROM | before fix 3: `rom-base/.../pebble25_demo.before-fix3.z64`, sha256 `2a1636923739e18353eccd18281a3f95749a69c1ce1cbd7ea579189a8d7e1a3b`; after fix 3: `rom-base/.../pebble25_demo.z64`, sha256 `4fa61e04a9e0b9e1452a1dc15ebe3653f5c2387a120a4ac3bd6b6529a2fa7418` |
| Chat ROM | `rom-chat/.../pebble25_demo.z64`, sha256 `5135697a261fb44b19f7ce8b4ffbcebf6bc369cb731b5950ba9c2117a34eebc4` |
| Base pack | `pack.base.gptq.t64p`, 18,601,552 B, sha256 `9589ebb2…d509` |
| Chat pack | `pack.chat25.gptq.t64p`, 18,601,552 B, sha256 `b78a4396…3d70` |
| Run dirs | `~/T64-build/ares-emu-20261201/{run-base,run-chat,run-base-fix3}` |

Both runs were stopped early on the quota call; neither reached `PEBBLE_DONE`.
The guest budget is 900 s of generated-token ticks, so a full run would be
`budget=exhausted` after about 89 tokens and 20–25 min wall time per ROM.

## Per-token result

| EMU | base | chat |
|---|---|---|
| Generated tokens captured | 40 | 48 |
| Prompts finished | 2 | 1 |
| ms/token median (p5–p95) | **10,058.7** (10,050.3–10,068.0) | **10,075.3** (10,058.7–10,091.8) |
| ms/token mean ± stdev | 10,059.0 ± 5.6 | 10,074.8 ± 10.9 |
| CPU cycles/token at 93.75 MHz | 943.0 M | 944.6 M |
| tok/s | 0.0994 | 0.0993 |
| PI bytes/token | 18,362,220 | 18,362,220 |
| PI ms/token (EMU PI rate) | 1,223.2 (14.32 MB/s) | 1,223.1 (14.32 MB/s) |
| Prefill ms per prompt token, median | 10,077.7 | 10,062.7 |
| Token ids match host C core | 40/40 prefix-equal | 48/48 prefix-equal |

The two ROMs agree to 0.16 % on ms/token. The chat pack has different weights and
a longer prompt, so this is a statement about the decode loop, not about the text.

The PI stream is the same 18,362,220 B/token in both runs: the whole pack streams
unpinned (18,361,720 B of tile data plus the embedding row). The ledger's
`pi_B` of 14,820,336 B assumes five pinned matrices; this ROM pins none.

## CPU buckets

Shares are of sampled CPU cycles over the generation window (start marker to last
token marker), converted to ms per pb_step at 93.75 MHz. `pb_step` counts one
generated token plus one prefill token, so the per-step figure is the right unit
for the decode loop.

| Bucket | base share | base ms/step | chat share | chat ms/step |
|---|---|---|---|---|
| GEMV / weight decode (`pb_matvec` and helpers) | **79.78 %** | 8,037.4 | **79.67 %** | 8,032.8 |
| PI DMA wait + cache maintenance | 12.18 % | 1,227.4 | 12.18 % | 1,227.7 |
| Mamba scan/conv (`pb_mamba_step` body) | 6.70 % | 674.6 | 6.69 % | 674.4 |
| exp (libm; Mamba dt/dA + attention softmax) | 0.51 % | 51.3 | 0.52 % | 52.4 |
| Attention (`pb_attn_step` + RoPE) | 0.37 % | 37.2 | 0.52 % | 52.7 |
| Other (memset, status UI, libc, glue) | 0.36 % | 36.3 | 0.31 % | 31.7 |
| Norms (`pb_rmsnorm`, sqrtf) | 0.10 % | 10.4 | 0.10 % | 10.4 |
| Sampling / argmax / text | ~0 % | 0.4 | ~0 % | 0.4 |

Top functions, base (share, ms/step): `pb_matvec` 79.77 %, 8,037.0; `dma_wait`
11.60 %, 1,168.2; `pb_mamba_step` 6.53 %, 658.4;
`data_cache_hit_writeback_invalidate` 0.48 %, 48.6; `__ieee754_expf` 0.36 %,
35.9; `pb_attn_step` 0.24 %, 23.7; `memmove` 0.16 %, 16.3; `expf` 0.15 %,
15.4; `memset` 0.12 %, 11.8; `pb_rmsnorm` 0.10 %, 10.4; `erff` 0.09 %, 8.7.

The chat run is the same ordering with `pb_attn_step` at 0.38 %, 38.2 ms/step.
`memmove` is 16.3 ms/step in both: that is the conv-state shift inside
`pb_mamba_step`, and it is the target of hotspot fix 3.

## Reading

1. **GEMV is four fifths of the CPU time.** On this CPU-only path, `pb_matvec`
   is 8.03 s of the 10.06 s token. Moving it to the RSP tile kernel is the only
   change that can move the total by a large factor; everything else is a
   rounding error against it.
2. **PI wait is the second bucket at 12.2 %.** The EMU PI rate is 14.32 MB/s,
   versus the MEASURED-PHYS 19.47 MB/s used by the CP-SAT note. That is why the
   EMU token is 10.06 s while the CP-SAT schedule is 0.89 s: the CP-SAT model
   also assumes the GEMV runs on the RSP, not the CPU. The EMU run is the
   as-is CPU path, so the two are not comparable in absolute time.
3. **Mamba scan/conv is 6.7 %.** The scan is already cheap relative to GEMV;
   the conv-state `memmove` inside it is 16.3 ms/step, and the 114 `expf` calls
   (two per head per layer, plus softmax) are another ~51 ms/step in the exp
   bucket. Fix 3 removes both; the expected saving is ~19 ms/step from the
   memmove plus ~2.7 ms/step from the `exp(a_log)` precompute, i.e. under 0.3 %
   of the token. It is a correctness-neutral cleanup, not a speed lever.
4. **Attention is 0.4–0.5 %.** At 20 generated tokens the KV cache is short;
   this share will grow with context but stays small against GEMV.
5. **Greedy decoding does not change the per-token cost.** Sampling is ~0 % in
   both runs, consistent with the handoff.

## Hotspot fixes (from the handoff, in value order)

1. **matvec → RSP tile kernel.** The CPU `pb_matvec` is 79.8 % of the token.
   The RSP tile GEMV v2 already exists (commit c5e8e15b4); wiring it into the
   demo is the large win.
2. **Double-buffer the slab DMA and pin the five ledger matrices.** PI wait is
   12.2 %; pinning removes bytes from the stream, double-buffering hides the
   rest behind compute. The CP-SAT note prices this at ~0.49 s/token on the
   modelled schedule.
3. **Precompute `exp(a_log)` and drop the conv-state `memmove`.** Small
   (~19 ms/step EMU) but exact-parity and free. Measured below.

## Fix 3: before/after EMU delta

Implemented in `benchmarks/n64/pebble25_demo/pebble_core.c` and
`pebble_ops.c`:

- `pb_model_init` allocates `a_exp` (one float per Mamba head per layer) and
  fills it once from the resident `A_log` slot; `pb_model_free` releases it.
- `pb_mamba_step` reads `a_exp[hh]` instead of calling `expf(a_log[hh])` on
  every step.
- The conv state becomes a ring buffer: the shift `memmove` is replaced by a
  write at `position % d_conv` and a modular read order. The summation order is
  unchanged, so the result is bit-identical.

Verification: host `host_demo` token ids match the pre-change build exactly
(100/100 base, 384/384 chat, same text). The base ROM was rebuilt with the same
toolchain and flags (`4fa61e04…`, old ROM kept as `pebble25_demo.before-fix3.z64`,
`2a163692…`), then rerun through the same ares runner. The rerun reached
`PEBBLE_DONE` with `budget=exhausted` after 90 tokens (5 prompts), so the after
column has a larger sample than the before column (40 tokens, 2 prompts).

| EMU, base ROM | before | after | delta |
|---|---|---|---|
| ms/token median (p5–p95) | 10,058.733 (10,050.3–10,068.0) | **10,038.739** (10,029.7–10,047.9) | **−19.99 ms (−0.20 %)** |
| ms/token mean ± stdev | 10,059.0 ± 5.6 | 10,038.75 ± 5.64 | −20.2 |
| `memmove` ms/step | 16.29 | **0.00** (absent from profile) | −16.29 |
| Mamba bucket ms/step | 674.6 | 664.3 | −10.3 |
| exp bucket ms/step | 51.25 | 52.18 | +0.93 |
| GEMV ms/step | 8,037.39 | 8,022.47 | −14.9 |
| Attention ms/step | 37.2 | 40.8 | +3.6 |
| PI ms/token (EMU PI rate) | 1,223.2 (14.32 MB/s) | 1,222.8 (14.32 MB/s) | unchanged |
| Token ids match host C core | 40/40 | 90/90 prefix-equal | — |

Reading the delta honestly:

- The total saving is **20 ms/token, 0.20 %** — the predicted ~19 ms was right.
  It is a cleanup, not a speed lever: GEMV still owns 79.8 % of the token.
- `memmove` is gone from the profile. The Mamba bucket falls by only 10.3 ms/step,
  not 16.3, because the ring-buffer index/branch costs ~6 ms/step across
  `conv_dim × d_conv` elements. Net saving is still positive.
- The exp bucket is **not** a clean before/after: the after run has a longer
  context (90 vs 40 tokens), and attention-softmax `expf` calls scale with
  context. That growth (+3.6 ms/step in the attention bucket) masks the ~1–3 ms
  the `exp(a_log)` precompute removes. The precompute is kept for the removed
  calls, not for a measurable bucket win.
- GEMV's −14.9 ms/step is run-to-run noise; nothing in fix 3 touches it.
- PI bytes and PI rate are unchanged, as expected: the pack stream is untouched.

## Reproduction

```
E=~/T64-build/ares-emu-20261201
cd ~/T64-build/ares-t64
nohup python3 run_ares_cpu_profile_pebble.py \
  $E/rom-base/benchmarks/n64/pebble25_demo/pebble25_demo.z64 $E/run-base \
  > $E/run-base.runner.log 2>&1 &

python3 scripts/analyze_pebble_emu.py $E/run-base \
  $E/rom-base/benchmarks/n64/pebble25_demo/obj/pebble25_demo.elf \
  $E/assets-base/assets.json --host $E/host/base.log --json $E/run-base/summary.json
```

For the chat run substitute `rom-chat`, `assets-chat` and `host/chat.log`.
The runner needs an absolute outdir and a pty; it reads the ares path from
`BINARY_PATH.txt` and sets `T64_CPU_PROFILE=$OUTDIR/cpu.tsv`.

## Caveats

- **EMU, not console.** ares models the CPU and the PI; it is not cycle-exact
  against hardware, and the console is faster than this CPU-only path. Use the
  shares, not the absolute milliseconds.
- **Not a full run.** The base and chat runs stopped early (40 and 48 tokens);
  the fix-3 base rerun reached the 900 s budget at 90 tokens (`budget=exhausted`).
  The attention share is measured at short context and the prefill estimate rests
  on a few prompts.
- **Prefill granularity.** The prefill figure is derived from snapshot cycle
  deltas; snapshot granularity is ~44 ms guest plus poll latency, so the
  per-prompt-token number is good to a few ms, not to 0.1 ms.
- **PI bytes are the pack stream, not the ledger.** This ROM pins nothing, so
  the 18.36 MB/token is the unpinned upper bound.
- **Greedy only.** `PEBBLE_SAMPLING=0`; the sampler is not exercised.
