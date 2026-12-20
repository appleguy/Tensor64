# N1 skeleton ROM, first console run (ROM-only, PWD0, 128 tokens) — 2026-12-18 12:25 AM PST

Plan: sched-k32x3keep0-r51.5-measured-m32.json (1184 nodes, plan 502.3 ms). Run: run-8/guest_usb.log (mac ~/T64-build/i16-sc64-skel/run-8).
Executor: three unit chains (CPU/PI/RSP) in plan order; `dur` preds wait for completion, `issue` preds for the pred's start; 577 PI loads at PWD0 with 3x8 B head re-reads each (PWD3 window); 240 pair nodes run the real Muse pair kernel; 344 RSP nodes are calibrated spin ucode (15.5 iter/us); 21 CPU spins; SD node = 8 random 512 B direct reads + cfg id1 clear + re-arm; per-token arm/disarm.

| metric | value | plan |
|---|---|---|
| token mean / min / max (128 tokens) | **518.23 / 517.93 / 518.61 ms** | 502.3 (pessimistic 586.1) |
| PI busy (sum of load durations) | 485.0 ms | 486.7 |
| pair RSP busy | 230.3 ms (954.7 us each) | 227.4 |
| spin RSP busy | 229.6 ms | 224.4 |
| CPU spin | 10.1 ms | 10.1 |
| SD step | 6.68 ms | 6.85 |
| head re-reads (3x8 B per load, PWD3 window) | 3.9 ms/token (6.7 us/load) | not in plan |
| RSP launch prep, pair (args+DMEM load+PC) | 15.8 us avg (3.78 ms/token) | ~10 us |
| RSP launch issue avg over 584 launches | 7.9 us | |
| load issue (CPU) | 2.9 us | 11 us planned |

Verdict vs spec: mean 518.2 <= 520, max 518.6 <= 530 (p99 bound), no hangs: PASS, with 1.8 ms margin. Main gap to plan (+15.9 ms): head re-reads 3.9, pair/spin completion slack and per-launch prep ~12, rest is small chain slips.

Not covered (honest gaps): ROM payload is a fill pattern, so no bad-word check; gemv steps are spins (no real rsp_l1w4 DMA contention, no ucode swap cost); no per-token variation of ROM offsets (cart reads cycle 16 x 128 KiB blocks); load transfers not split at 128 KiB (all <=66 KB, aligned); only token 1 and 128 per-step dumps (N0, N127 lines).
Analyze with `python3 ana.py <log> <tok>`.

Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

## M3 (2026-12-18 ~12:50 AM PST): real gemv + pair kernels with ucode swaps, pattern check, per-token ROM shift (run-13)
Changes vs first cut: real `rsp_l1w4r` gemv (args3 = tiles/8 stripes, 4096 B out, operand fixed), ucode swaps (gemv/pair/spin) timed, ROM = 30 MB pattern file (`mkrom.py`), per-token shift `(tok*4104)&0xFFF8`, loads split at 128 KiB with 3x8 B head re-read into the real destination head after every segment, reduced header preds (4,547 edges), no per-pair DMEM zeroing, SD as 8 reads with RSP start/poll between reads.
| metric | M3b (run-13) | M3 w/ full edge scan + zeroing (run-11) | plan |
|---|---|---|---|
| token mean / min / max | **514.56 / 514.31 / 514.83 ms** | 540.58 / 540.20 / 540.96 | 502.3 |
| PI busy | 492.7 | 504.9 | 486.7 |
| pair busy | 226.5 | 238.2 | 227.4 |
| gemv+spin RSP busy | 223.1 | 229.4 | 224.4 |
| SD step | 7.5 | 6.8 | 6.85 |
| head re-read | 5.3 ms/token | 5.3 | none |
| ucode swaps / token | 43 gemv-loads 12.9 us, 23 pair-loads 11.7 us, 48 spin-loads 2.8 us (~0.96 ms total) | same | not modelled |
| launch prep (args write + load_data + PC) | gemv 3.6 us, pair 3.8 us, spin 1.0 us | 4.7 / 18.5 / 1.1 | ~10 |
| launch->halt | gemv 586 us avg, pair 937 us, spin 65 us | | |
| done->next launch gap on RSP | 188 us avg (includes waiting on data/preds) | 207 | |
Pattern check (first 2, middle, last 2 words of every load): 9 bad loads in 128 tokens (73,856 loads), always only word 0 wrong, always a segment whose head sits at 0x7e8..0x7f8 mod 0x800 (first six logged: 0xa597e8, 0xa9aff0, 0x17697e8, 0xf5a7f0, 0xdd37f0, 0x169ffe8). The 3x8 B head re-read at PWD3 does not repair those heads: a gateware/PI first-word issue within 24 B before a 2 KiB boundary.
Verdict vs spec thresholds: mean 514.6 <= 520, max 514.8 <= 530 PASS on time, but 9 bad words -> FAIL by "any bad word" rule until the 2 KiB-boundary heads are handled (cheap software workaround: align/shift segment heads, or re-read 16 B at PWD3 into the real head).
Remaining gaps: pair operands are not real data; gemv operand fixed, no attention/norm/route kernels; M3 does not model RDRAM CPU traffic.

## M4 (12:46 AM PST Dec 18): aligned heads (ML planner rule) + glitch characterization
Skeleton heads shifted to the next 2 KiB block when the head lies in the last 24 B (`ALIGN=1`).
| run | head re-read | mean / min / max ms | bad words |
|---|---|---|---|
| run-14 | yes | 514.61 / 514.29 / 514.97 | 0 / 73,856 loads |
| run-15 | yes | 514.60 / 514.41 / 514.86 | 0 |
| run-16 | no (time-only) | 509.52 / 509.31 / 509.81 | 73,856 (every load, word 0 only) |
Head re-reads cost 5.1 ms/token.
Glitch ROM (`../glitch/`, guest_usb.log; per mode 6,144 DMAs per length for 8..512 B, 1,536 for 4 KiB, 24 for 41,280 B, heads at every 8 B offset of a 2 KiB block, varied 128 KiB blocks, profile switched before each DMA):
- PWD0: word 0 wrong on 100% of DMAs, every length and offset (8 B .. 41 KB); words 1..end never wrong (checked all words for <=512 B, sampled otherwise, plus last word).
- PWD1 and PWD2: 0 bad words in all lengths.
- PWD3 (the head-re-read mode): 1-2% of 8..512 B reads have word 0 wrong (67-102 per 6,144), 11/1,536 at 4 KiB, 0/24 at 41 KB; failures spread over all offsets in the 2 KiB block (no clear 0x7e8 cluster in this sweep), so the PWD3 head read itself is marginal; 3 re-reads leave ~9 in 73,856 loads, and ALIGN removed those in 256 tokens of runs. Lastword bad: 11/6,144 at PWD3 len 8 only (that word is word 0).
- Not tied to DMA length; only word 0 is ever wrong.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

## M5 (1:45 AM PST Dec 18): 8 B lead-in vs head re-read, repair-read matrix (ML request 259611365846274048; ROM-only)
Test 1 (glitch2, `../glitch/run-2`): DMA starts 8/16/32 B early, data checked after the lead-in, PWD0 LAT 0x28, 1,536 DMAs per case, lengths 8/64/512/4096: lead 0 -> word 0 bad 1536/1536; lead 8, 16 and 32 -> 1/1536 each (the same one event, likely the first DMA after arming). Lengths >8 show last-word errors (2..47 of 1,536) at ANY lead including 0: those are my sweep crossing 128 KiB boundaries unsplit (rate ~ len/128 KiB), not lead-in related.
Test 2: 8 B repair read after a 64 B PWD0 read, 2,048 each, word 0 bad / word 1 bad:
| LAT\PWD | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|
| 3 | 2047/1257 | 1519/30 | 908/28 | 32/6 | 29/0 |
| 4 | 1561/41 | 902/34 | 29/33 | 21/3 | 19/0 |
| 5 | 889/30 | 25/37 | 28/13 | 28/3 | 17/0 |
| 6 | 29/37 | 21/34 | 25/2 | 29/0 | 1/0 |
| 8 | 22/30 | 24/5 | 16/0 | 4/0 | 0/0 |
| 12 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| 40 (0x28) | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
(the earlier PWD3/LAT5 repair mode: 28/2048 = 1.4% word-0 failures, matches M4.) Any LAT >= 12 repair read is clean at every PWD in 2,048 reads; word 1 also fails (rarely) at fast settings, so the repair read at LAT5 can corrupt words 0 and 1.
Test 3 (skeleton, `LEAD=1 HEADFIX=0`, segment DMA starts 8 B early into dst-8 with the 8 B saved and restored; segments starting at a 128 KiB page start cannot lead in and use the old 3x8 B re-read): run-17 (no fallback) mean 511.0 ms, 12 bad words, all at 128 KiB page-start heads; with the fallback run-19 511.996 ms 0 bad, run-20 511.992 ms 0 bad (512.5 max); head cost 1.3 ms/token (was 5.1 ms). Restoring dst-8 needs 8 B of padding before every load destination in the planner.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

## M6 (2:27 AM PST Dec 18): page-start repair at LAT12/PWD1 (1 read), 256-token run and 35-min soak
Config: LEAD=1; head repair only for 128 KiB page-start segments, one 8 B read at LAT 12 / PWD 1 into the destination.
- run-21 (256 tokens): mean 511.39 ms (min 511.08, max 511.72), 0 bad words.
- run-23 (soak, 4,200 tokens = 35.8 min, 310 K loads checked at 5 points each): mean 511.09 ms (min 510.54, max 511.72), 0 bad words, no SD failures, head cost 0.54 ms/token (was 1.3 with 3x PWD3/LAT5 repairs, 5.1 with head re-reads of all loads). Per-token log every 64 tokens (run-22 was cut at 540 s by coldrun's fixed deadline; run-23 used `coldrun_soak.py` on mac with a 2,500 s deadline).
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
