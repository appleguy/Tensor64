# G3 visitor RDRAM ledger v2

Scope: linked visitor shell and staged 16K tokenizer with **synthetic untrained**
model weights, not a validated trained production model. Reference ROM
`8389db01`, ELF `d4bcf079`, `runtime_binding/visitor_frozen_lean_ring2_v1`,
physical `visitor_frozen_lean_ring2_run_v1` (prompt `hi`, 64 outputs).
Reproduce with `rdram_ledger.py BUILD --visitor --base BASE --physical-run RUN
--tool-prefix /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain/bin/mips64-elf-`.

| Address partition | Bytes | Evidence |
|---|---:|---|
| vectors | 392 | ELF/map |
| text | 237,136 | ELF/map, per-object rows in JSON |
| rodata | 322,512 | ELF/map, per-object rows in JSON |
| data / small data | 17,544 / 416 | ELF/map |
| bss / small bss | 1,125,912 / 800 | ELF/map |
| eh_frame / ABI / ctors | 4 / 24 / 24 | ELF/map |
| link alignment / reserved | 668 | ELF section boundaries |
| heap reservation (includes allocator free) | 6,617,640 | libdragon heap ABI |
| stack reservation | 65,536 | libdragon heap ABI |
| UNACCOUNTED | 0 | map coverage |
| **Total** | **8,388,608** | disjoint address partition |

Sampled RDRAM high-water 6,493,680; heap peak used 4,722,712 and aggregate
heap free 1,894,928, derived from source `sample_heap()` and that capture.
Free is not necessarily contiguous; samples and one short prompt are not a
worst-case bound. Heap annotations, not extra partition rows: 2,757,376 ring,
1,089,792 head, 208,896 router, 264,192 Engram projection, 67,648 resident
asset, and one 122,880-byte framebuffer pixel plane (allocator overhead extra).

## Proposed MOVE rows, sorted by size

SC64 tokenizer migration is owned by t64-tok-sc64; this ledger does not perform
it. Addresses below are inclusive starts; ranges in JSON are half-open.
Savings use 19.46 MB/s and equal-sized shared-prefix weights resident, read
once per token, before transfer overhead or contention. These are candidates,
not demonstrated simultaneous savings; production dependencies remain open.

| Row | Address | Bytes | Source-derived touches; fetch cost | Gross ms/token |
|---|---|---:|---|---:|
| merge/rank table | `8003f730` | 128,952 | prompt only; variable binary searches, transfer cost unknown | 6.627 |
| token pool | `8006f0f0` | 100,313 | variable piece bytes once/output; bytes/19,460 ms | 5.155 |
| offset index | `8005f0e8` | 65,540 | two 4-byte entries/output; ideal 0.000411 ms before DMA overhead | 3.368 |
| telemetry log | `801954d0` | 32,768 | diagnostic writes; drop, no fetch | 1.684 |
| byte IDs | `8005eee8` | 512 | one lookup/input byte during prompt; transfer cost unknown | 0.026 |

MOVE total 328,085 B, including 295,317 B tokenizer tables; 16.859 ms/token
is a theoretical gross ceiling, not a measured net result. Fetch costs for
prompt encoding and actual output pieces require a specific cart layout, and
flash speed cannot be assumed equal to the quoted SDRAM rate. Error handling,
telemetry dependencies, DMA granularity, cache and PI arbitration can reduce
or erase gains. Every criterion and touch field in the JSON is source-derived,
preliminary, and **not** proof that remaining bytes satisfy the owner policy;
the mixed heap row and unmeasured linked state require deeper analysis.

The opt-in stack-paint ROM `b9a6c302`, ELF `27915afb`, physical capture
`runtime_binding/visitor_stack_ledger_16541`, used prompt `hi` and emitted the
same 64 IDs as the reference (no full-logit CRC comparison). Painted writes
reached **14,704 B**, after an initial 560 B frame, with 62,848 B painted;
it sees neither startup nor untouched frames and is not a worst-case bound.
This separately linked diagnostic has high-water 6,494,256 B, sampled heap free
1,894,352 B, UNACCOUNTED 0; the table above is the original reference ELF.
Full bank SHA/extents verified; console parked. Results are synthetic/untrained.
