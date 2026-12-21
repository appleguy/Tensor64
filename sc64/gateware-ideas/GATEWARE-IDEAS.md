# SC64 gateware change ideas: SD random read and n-gram lookup (ideas register, NOT approved work)

Status: paper only, created 2026-12-20 3:35 PM PST by tensor64-sc64 at owner request ("save where we can find it"). No gateware work is planned or approved. Add new ideas as sections; keep evidence links absolute or repo-relative. Related earlier note: `docs/research_notes/2026-10-24_sc64_gateware_read_path_idea_v1.md` (PI read path; confirm against current RTL). Skill: `.claude/skills/sc64-gateware`. Public-SoTA-first rule applies (owner 2026-12-20): cite primary sources before adopting.

## 0. Baseline and n-gram layout (lead 2026-12-20; measured bottleneck and data mismatch first)
Bottleneck: SC64 path >= 0.45 ms of 0.80 ms per random read (card+reader 0.31-0.34 ms); BRAM-copy vs FatFs data mismatch unresolved (`sc64/m19/RESULT-sd-async.md`). Baseline: 8 x 512 B reads/token. Lead's layout: one anchor sector + up to 6 same-step FP16 companions (64 B aligned ID header + seven 64 B rows): simulated mean reads 5.295 (A) / 5.315 (B) at 960 MiB, worst case unchanged at 8 (`lead/stack-20261219/proof/ngram_pages.py`, `evidence/ngram-pages-{A,B}-20.json`). Layout-only, no gateware needed. Search terms: Engram, n-gram, SD, raw sector, SC64, gateware. Promotion = named owner + explicit decision + native goal, cross-linked here; no separate tracker. Public sources: SD Association bus-speed table https://www.sdcard.org/developers/sd-standard-overview/bus-speed-default-speed-high-speed-uhs-sd-express ; card latency leads in `sc64/sdcard-20261220/research/RESULT.md`. Per-idea promotion observation: G1 firmware-vs-card split of the 0.45 ms (RTL/firmware read); G2 N-sector gather beating N singles on hardware; G3 PI-safe done flag read during PI DMA; G4 cfg1 side effect removed; G5 prefetch hides >=1 read; G6 CPU compare cost measured >0.1 ms/token; G7 BRAM target needed; G8 PI MB/s unchanged while SD streams.

## 1. Where the time goes today (measured)
| item | value | source |
|---|---|---|
| random 512 B read via SC64 (raw `'I'`+`'s'` count 1) | 796 us mean, p50 794, p99 817 | `sc64/sdtest/RESULT.md` run-1 |
| contiguous 8 / 16 sectors, one command | 979 / 1157 us (= ~0.78 ms fixed + ~24 us/sector, ~21 MB/s ~ 50 MHz x 4-bit wire rate) | same |
| 16 separate 1-sector commands | 8584 us (~536 us each, sequential) | same |
| FatFs read of same sector | 856 us (~60 us FS overhead) | `unified-planner-20261217/sd-fidelity-20261219/RESULT.md` |
| `'I'` sector-set command | ~155 us | same / sd_path.md |
| same card, USB reader, rand 512 B | 308-342 us (includes reader; card time <= this) | `sc64/sdcard-20261220/RESULT.md` |
| BRAM->RDRAM PI copy, 512 B | 15.7 us (PWD0 skeleton) | `sc64/m19/RESULT-sd-async.md` |
=> >= ~0.45 ms per read is the SC64 path, not the card. Firmware has no CMD17 path: every read is CMD18 + sync + CMD12 (`sd.c:565-600`, `cfg.c`).
Console cost of current n-gram lookups: 8 reads/token ~ +5.2 ms (serialized), async-through-BRAM +6.0 ms (no gain) at 515 ms/token (`sc64/m19/RESULT-sd-async.md`).

## 2. Hard limits gateware cannot remove
Card access time (~0.2-0.3 ms); 3.3 V / 50 MHz 4-bit (UHS needs 1.8 V switching = hardware change, not allowed); PI at ~49.4 MB/s (PWD0) is what dominates the token.

## 3. Candidate gateware changes (unvalidated; effect = ceiling estimates, not measured)
G1 Hardware read sequencer: issue CMD18/CMD12 and the stop/busy handling in logic instead of MCU firmware. Target: the ~0.45 ms SC64-side overhead per read. Estimate 0.8 -> ~0.4-0.5 ms/read. Unknown split of the 0.45 ms between firmware, gateware, card setup (RTL/firmware not read for this).
G2 Gather/scatter command: host writes a list of N sector addresses once; logic reads them back to back into BRAM slots, interrupts or sets a done bit once. Removes per-read `'I'` (155 us) + command round trips; fits the n-gram pattern (8 independent random rows/token, or fewer after the sector-packing proposal). Paper estimate: 8 reads -> ~8x(0.4-0.5) ms but with one host command; overlaps with PI weight stream.
G3 PI-safe completion: a completion/IRQ or status readable during a hard PI DMA (today the register window can't be PIO'd while a PI DMA is in flight, so polling is only at PI-idle segment boundaries; measured cost 1.17 ms/token of idle-gap work in the async skeleton, `sc64/ladder/skel-sd/`). Or doorbell + DMA-completion pushed into a PI-visible memory word.
G4 SD->BRAM->RDRAM staging that does not need the N64 CPU to clear config id 1 / re-arm after each read (reads set cfg id 1 = 4, corrupting PWD0 reads; fix is `sc64_cmd('C',1,0,0,0); arm(2); profile(0x28,0)` after every SD op, ~0.2 ms).
G5 Prefetch/next-token hint: allow the host to queue the next token's first-bank read while the current token is streaming (depends on G2/G3; blocked today by dependency of other banks on the anchor sector).
G6 Row/ID filter in logic for the packed layout (anchor sector with ID header + 7 rows): compare the 6 stored IDs against requested IDs in hardware and return only the missing set; or return the sector parsed into aligned slots. Saves CPU compare/copy (small; CPU is not the bottleneck).
G7 BRAM target is never PI-gated (cart SDRAM staging is gated while PI is active, `memory_arbiter.sv:42/52`); any new engine should target BRAM or a dedicated buffer. BRAM window today: 8 KiB at 0x1FFE0000, max 16 sectors/command.

G8 SD-as-capacity-extension (owner idea 2026-12-20 3:41 PM PST; correction of my earlier "extra bandwidth" wording): every SD byte still crosses PI after landing in cart SDRAM (or BRAM), so SD adds NO weight bandwidth. It adds CAPACITY beyond the 64 MiB cart SDRAM: keep part of an expert in SDRAM, and stream the remainder SD->SDRAM in parallel while PI reads the resident part, so per-token PI bandwidth is unchanged while resident-model size is no longer capped by SDRAM. Needs: SD->SDRAM multi-block streaming (G1/G4 style, ~20-23 MB/s ceiling; wire limit 25 MB/s), SD DMA running during hard PI DMA with SDRAM arbitration that does not starve PI (today SD->SDRAM is gated while PI active, `memory_arbiter.sv:42/52`), completion visible without PIO during DMA (G3), and a planner that sequences expert parts so each streamed chunk lands before use (22 MB/s ~ 11 MB per 515 ms token; SDRAM staging space bounds lookahead). Medium-term quality experiment, not realistic today (owner). Promotion evidence: a gateware sim or hardware test showing PI MB/s unchanged (<=1%) while SD streams >=15 MB/s into SDRAM. Public basis to collect: weight streaming/offload schedulers (e.g. LLM in a flash, FlexGen).

G9 RSP/ucode CRC32 (deferred from CRC/bands decision, ML acting lead 2026-12-20 5:24 PM PST): move per-token bit-exact CRC32 over the 8 KiB band state to the RSP. Removes ~1.2 ms CPU (table CRC 0.15 us/B; `sc64/ladder/hostpath/RESULT.md`). Paper only; needs RSP ucode + DMA, nothing measured. Promotion observation: node budget becomes binding after the +0.5 ms table-CRC budget, or CPU time is needed elsewhere.

## 4. N-gram / speed relevance
- N1 table: 512 MiB fp16, 8 independent hashed row reads per token (`trainer_core/l1/decoder.py engram_keys`, `image.py`), 64 B rows, effectively one sector each. Savings options so far: sector packing (lead `proof/ngram_pages.py`: 8 -> 5.30 reads full-context mean, 960 MiB, worst case still 8) - software/layout only, no gateware needed.
- Gateware value is largest for G2 (batch) and G3 (overlap), because the n-gram path is 8 small random reads where fixed per-command cost dominates (0.78 ms fixed vs 24 us/sector).
- Raw SD partition now exists (`sc64/sdcard-20261220/RESULT.md`): start LBA 238,284,288, 5.75 GiB, no FatFs per read.

## 5. Open questions before any gateware work
1. Read the SC64 RTL + firmware to attribute the 0.45 ms (firmware loops vs SD controller vs card NAC). 2. Is the SD controller shared hard logic or MCU bit-banged? 3. Public/SoTA: how do other flash-offload designs batch small random reads (e.g. LLM-in-a-flash, MaxEmbed/replication papers, SD host controller queueing/A2 CQ)? 4. Re-run the Oct-21 overlap probe vs my Dec-20 skeleton to resolve their conflict (async -5.4 ms vs +0.9). 5. Does anything beat BRAM->PI copy for landing rows in RDRAM?

Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
