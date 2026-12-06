# Pebble-25M demo: double-buffered async slab DMA (t64-pipeline)

Date: 2026-12-01 · Lane: t64-pipeline · Target: `benchmarks/n64/pebble25_demo/main.c` (pack reader only)
Baseline: `e37068c3a` (main), base pack `pack.base.gptq.t64p` sha256 `9589ebb2…d509`, assets-base prompts/vocab.

## What and why

The per-token critical path is the pack stream: `pb_matvec` reads a slab (codes, then
scales), computes it, reads the next slab. The reader was fully synchronous —
`dma_wait` for the whole transfer per slab — so the CPU idled in PI wait for ~12.2 %
of EMU CPU (base ROM, Ares). CP-SAT priced overlap/pipelining at −0.21 s/token; this
change implements it with an offset-keyed sequential prefetch ring.

## Design (main.c only)

- 4 staging slots × 128 KiB, each its own `memalign(16)` allocation, padded to a
  multiple of 16 (per-slab buffer constraint, e37068c3a). 128 KiB ≥ largest slab
  read (codes slab 32×3072 = 98 304 B = 96 KiB).
- After serving any read `(off, sz)`, `stage_prefetch(off+sz, sz)` kicks an
  asynchronous PI DMA of the next sequential slab into a free slot
  (`stage_async`: 64 KiB chunking, `data_cache_hit_writeback_invalidate` on the
  destination **before** each `dma_read_async`, no `dma_wait`).
- `cart_read` first checks the ring for an exact `(off, sz)` match. Hit:
  `dma_wait` + `memcpy(slot→dst)` + free slot + prefetch the one after. The wait
  happens on a transfer that mostly completed while the CPU computed the previous
  slab; the read is served by a memcpy, not a blocking PI wait.
- Miss: original synchronous chunked path unchanged, then the prefetch is queued.
- Guards: no prefetch when the ring is full, the range exceeds the pack, the size
  exceeds a slot, or the PI source address is odd (would need the bounce path).
  Re-requesting an in-flight `(off, sz)` is a no-op.
- Cache rule 57fd2bd4f / e37068c3a honored: writeback+invalidate before, never
  after; the CPU never touches a slot while its DMA is in flight (a slot is only
  read after `dma_wait` in the hit path, and only reused after being freed there).
- `#ifndef PEBBLE_DBLBUF / #define PEBBLE_DBLBUF 1` gate: the committed default (1)
  is the pipelined reader; `-DPEBBLE_DBLBUF=0` compiles the original synchronous
  reader from the same source for the A/B "before".

Why tokens are identical: the prefetch changes **when** a slab's bytes arrive and
**where they land first** (slot vs dst), never **what** arrives — same pack offsets,
same sizes, same core decode. Host parity is the check.

## Build / measure method

- ROM: mac.local, toolchain `/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain`,
  fresh `obj_before` (`-DPEBBLE_DBLBUF=0` via env `CFLAGS` merge) / `obj_after`
  (default `=1`), base pack + assets-base, `PEBBLE_GEN=20 PEBBLE_SAMPLING=0 PEBBLE_EMU_LOG=1`.
- Host: `Makefile.host` `pebble_host_demo` before/after on the same pack/assets;
  host PI stubs make the prefetch a plain memcpy — control-flow/decode evidence
  only, never timing.
- EMU: Ares headless via `run_ares_cpu_profile_pebble.py` under
  `flock /tmp/t64-ares.lock` + `nice -n 10`; analysis via
  `analyze_pebble_emu.py --host <hostlog> --json` (ms/token, CPU buckets incl.
  "PI DMA wait + cache", host token match).

## Results

EMU = Ares headless (patched t64-rsp-profiler build `3de43694…`, `PEBBLE_EMU_LOG=1`);
HOST = `pebble_host_demo` (decode/control-flow evidence, never timing).
**All ms/token numbers below are EMU — Ares is not physical timing.**

| | ROM z64 sha256 | EMU tokens | EMU ms/token (median) | "PI DMA wait + cache" share | host match |
|---|---|---|---|---|---|
| before (`PEBBLE_DBLBUF=0`) | `4b501150…83f8c8` | 90 | 10,036.9 (mean 10,037.0, p5–p95 10,027.6–10,046.3) | 12.11% (`dma_wait` 11.62% + cache 0.48%) | 90/100 prefix equal |
| after (`PEBBLE_DBLBUF=1`) | `762ad5e8…7aedc31` | 91 | 9,956.2 (mean 9,955.9, p5–p95 9,946.3–9,965.2) | 12.34% (`dma_wait` 11.68% + cache 0.49%) | 91/100 prefix equal |

**Net EMU effect: −80.7 ms/token decode (−0.80 %)**, uniform across tokens
(before/after p5–p95 ranges do not overlap; prefill 10,061.2 → 9,973.9
ms/prefill-token). Both runs hit the guest tick budget (`budget=exhausted`); the
after ROM fit one extra token (91 vs 90) in the same budget. Wall time equal
(1,446.8 s vs 1,445.0 s).

Reading the buckets:

- Guest PI transfer time is **unchanged**: `pi_ms/token` 1,223.1 → 1,228.0;
  `pi_bytes/token` fixed at 18,362,220. The bytes still cross the PI at the same
  rate — only when the CPU waits for them changed.
- The profiler attributes the saving to the matvec slab-serve path:
  `pb_matvec` 8,023.0 → 7,943.2 ms/step (−79.8), while the `dma_wait` bucket is
  flat (11.62 % → 11.68 %). Consistent with slab reads served by memcpy from an
  already-landed slab instead of a full blocking transfer; most of the per-token
  PI wait is not eliminated (it serializes with compute in the EMU), so the net
  win is the fraction that genuinely overlapped.
- The measured −80.7 ms/token is ≈38 % of the CP-SAT pipelining estimate
  (−210 ms/token): the overlap lever is real but worth less in the EMU than the
  model priced, because overlapped DMA does not buy fully free CPU time there.

Token parity (HOST): 100/100 token ids identical before/after; EMU before (90) =
EMU after prefix (90) = host prefix, EMU after (91) = host prefix (91), no
mismatches. After-run host `pi_ticks`/step are consistently higher (ring prefetch
copies active) while `pi_dma` stays 2,341/token — every pack byte crosses the PI
exactly once in both builds.

## Notes / caveats

- Ares is EMU evidence, not physical timing; label all numbers EMU/HOST. The
  −80.7 ms/token figure must not be quoted as a console number.
- Staging ring adds 512 KiB heap (4×128 KiB) on top of the demo's existing
  allocations; arena at init 5,665,984 → 6,185,344 B; fits the 8 MiB RDRAM
  budget with the 256 KiB stack reservation. ROM text +768 B.
- Reads larger than 128 KiB skip the prefetch and use the synchronous path; the
  ring never corrupts their data.
- Default build (`PEBBLE_DBLBUF` unset) compiles the pipelined reader (=1): the
  committed ROM behaviour is the new one — decode output unchanged (parity
  evidence above), DMA schedule and timing changed as measured.

## Status addendum (re-verified 2026-12-05, on resume)

Re-checked the gates against the archived artifacts on mac.local, all still hold:
`lane_before.toks` vs `lane_after.toks` (HOST, 100 tokens each) are byte-identical;
EMU `run-dblbuf-before` (90 tokens) and `run-dbluf-after` (91) are prefix-equal to
the HOST stream, including the first 16 tokens. ROM shas on disk still match the
table above (`4b501150…83f8c8` / `762ad5e8…7aedc31`).

**This ring is no longer the shipped reader.** It was replaced by 21ef4b2b5
("pebble25: zero-copy cart read-ahead for the RSP path", 2026-12-05), which
DMA's the next group's records straight into a third slot instead of staging
through a copy: the ring's slots filled without hitting, and the memcpy made a
hit slower than the transfer it saved. That change measured 2689 → 1959
ms/token PHYSICAL with 160/160 token ids equal to the host path. Read this note
as the record of what the offset-keyed staging ring was worth (−0.80 % EMU),
not as the current design.
