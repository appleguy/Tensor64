# Luna task: SD tail-latency probe ROM (2026-10-19 17:2x PDT)

Delegate task (Codex gpt-6-luna xhigh) from the T64 Co-design Lead (`t64-codesign`). Receipt to me is authorized: finish by writing
the zd result file this tab was given (no herdr message, no selector). Timebox ~60 min. Build only: no console, cart, USB or serial
access (I run HIL under the SC64 lock).

## Why
Candidate C1 (Engram rows on the 512 MB SD card, 8 random 512 B reads/token) rests on p50 793 us / p99 839 us for isolated reads
(MEASURED-PHYS, `docs/research_notes/2026-10-17_sd_measured_v1.md`, 6,000 reads, no max/p99.9 reported) and on SD reads serializing
with PI DMA (same file, 0% overlap). Two blind reviewers flagged the unmeasured tail: card garbage-collection stalls could put tens of
ms on the token critical path, especially once C2/C3 stream weights over PI every token.

## Build (new files only; reuse `benchmarks/n64/sc64_sd_engram.c`, `sd_probe_stats.h`, `sd_probe_geometry.h`, crash recovery)
New ROM `sd_tail_probe` (own Makefile target or own dir; do not edit other agents' dirty files under `benchmarks/n64/probe_rom1a/`
or ROM 2 files). READ-ONLY SD: no SD writes or format/erase commands of any kind (keep the read-only guard the existing safe probe
uses). `t64_crash_recovery_install();` first line of main. Cases, each with per-read COUNT timestamps (record every sample in a
compact histogram + the top-32 largest samples with their index and LBA, not just percentiles):
1. `RND_512B_100K`: 100,000 random 512 B reads, uniformly random LBAs over the first 512 MB (or the card's safe readable range the
   existing probe uses; state it).
2. `TOKEN_8RND`: 12,500 "tokens" of 8 random 512 B reads issued back to back; per-token sum distribution.
3. `TOKEN_8RND_PLUS_PI`: the same 8 reads per token, then a PI DMA burst from cart SDRAM of 7.1 MB per token in 64 KiB chunks
   (the C3 load; reduce token count to fit ~120 s total and state it), timing the SD part and the PI part separately per token.
   Also one variant with the 8 SD reads issued between PI chunks (mid-stream) instead of before them.
Report p50/p95/p99/p99.9/max and the top-32 samples per case over USB in the existing capture schema style (or a new schema with a
host parser + test). Keep total ROM run time under ~6 minutes.

## Frozen predictions (mine, before any run; copy into the receipt unchanged, then add your own as a separate frozen line)
- RND_512B_100K: p50 793 us [785, 805]; p99.9 0.95 ms [0.85, 5.0]; max 8 ms [1.0, 60].
- TOKEN_8RND: per-token p50 6.4 ms [6.2, 6.7]; p99.9 7.5 ms [6.8, 20].
- TOKEN_8RND_PLUS_PI: SD part distribution within 5% of TOKEN_8RND at p50 (serialization, no interference) ; PI part p50 within 3%
  of 7.1 MB at the measured streaming rate for 64 KiB chunks; mid-stream variant total = before-variant total within 2% at p50.
- Fable's acceptance rule to evaluate: accept per-token SD if 8 x p99.9(single read) < 30 ms.

## Deliver
Host tests for the parser/stats pass; ROM built natively (`N64_INST=/Users/tech/.local/share/n64-toolchain`, read-only), ROM sha256 +
size; a HIL runner `scripts/run_sd_tail_probe_physical.py` modeled on `scripts/run_sd_measured_physical.py` (uses `sc64_session`,
timeout, AUX reboot on exit, raw logs to `benchmarks/n64/results/physical-sc64/sd-tail-<date>/`); receipt
`docs/research_notes/2026-10-19_sd_tail_probe_build_receipt_v1.md` with predictions, build command, sha256 and the exact HIL command.
Commit predictions first (separate commit), then the rest, on main (`scripts/check_upstream_main_only.sh` first; pull --rebase if
origin moved; stage only your files). Write the zd result.json with commits, ROM path + sha256 and a <=1000-char summary.
