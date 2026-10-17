# GLM-5.3 Flash R4 strategic review: coordinator triage (2026-10-17)

Source: `/Volumes/NVM/AI Agent Runtime/benchmarks/colibri-optimization-20261014/strategic-review/flash-cache-on-r4/long/answer.md`
(GLM saw a brief + four excerpts pinned at main@2a65fa0; checked here against main@e662575).

**Usefulness verdict: moderate.** Strong on arithmetic/consistency auditing of the brief; most architecture
advice targets the superseded SD/Option-C framing (Ultra now = L231 base + concise SFT + cart-resident hashed
INT4 Engram v3, physically bit-exact at 2.31 tok/s / 6.89 MiB peak, see `2026-10-16_engram_parity_root_cause_v1.md`).

## Accepted (actioned)

| ID | Claim | Verified against main | Action |
|---|---|---|---|
| A1 | "7.60 MiB" label wrong; 7,597,480 B = 7.245 MiB | TRUE: `codesign/include/rdram_memory_map.h:141`, visualizer, floorplan skill say "7.60 MiB". Byte constant is correct, so budgets are safe; label only | Luna T1: relabel to "7.245 MiB (7,597,480 B)" |
| A7c | `collision_rejections` counts empty (invalid-flag) slots | TRUE: `benchmarks/n64/sc64_sd_engram.c:409` | Luna T1: add `empty_slot_misses` counter (SD path is non-Ultra; low priority) |
| A7a | `poll_ready` has no deadline | PARTLY: `sc64_sd_engram_wait_ready` has a timeout, but `timeout_cycles==0` means unbounded | Luna T1: make 0 mean a default finite timeout, or assert callers pass nonzero |
| P6 | Builder-vs-runtime hash golden cross-check at scale | GAP: `test_engram_reference.c` checks ONE golden vector | Luna T2: ≥1e6 random (order-2/3) keys × all 8 tables, Python training hash vs C `engram_v2_hash*`, plus INT4/INT8 dequant parity; CI-runnable on host |
| §4 | Bind hardware results to artifact hashes | PARTLY DONE: the 10-16 "parity failure" was a stale `sim_expected_v1.json`; 2298881 added an mtime-based test guard, and the verifier already binds ROM/ELF/weights SHA | Luna T3: replace mtime with content binding: fixture records `sim_source_sha256` of the sim deps; `verify_e2e_physical_sram_v1.py` refuses on mismatch |
| A8 | Small-n evals reported without CIs | TRUE for scorecard (ifeval_lite_120, freeform) | Luna T4: Wilson 95% CIs in `scorecard_report_v1` |
| §3 | Abstention data to avoid confident hallucination after SFT | Consistent with owner rule (keep genuine "I'm not sure", no refusals) | Fold into the sequence-KD teacher pipeline spec: teacher emits calibrated "I'm not sure" when source lacks the fact |
| §1.4 | Report NLL on Engram-hit vs miss tokens | Not in scorecard | Backlog: add to Engram v3 sweep analysis |

## Rejected / superseded

- **A2 (ROM layout lacks collision verification):** by design. Engram v2/v3 is multi-head hashed (DeepSeek-style), keyless; collisions are seen identically in training and inference, and the gate learns to discount them. Not a silent-corruption bug.
- **A3/A4/A5/A6, §2 SD layout density, dense centroid routing:** SD-bank path is not the Ultra deployment path (cart-resident). Park unless Option A is revived.
- **P1 few-shot/decoding triage of 0/48:** superseded. SFT arms and IFEval/sampled-efficiency evals exist; IF ~6% is the measured gap and the remedy (sequence-KD answers + DPO) is already chosen.
- **§3 SFT LR/freeze hypotheses:** superseded by measured SFT sweeps (s1v3c96_200 recipe on L231).
- **Factorized head r-sweep (P5):** not on current critical path; current head fits (6.89 MiB peak).
- **§6 latency speculation:** superseded by physical 433 ms/token measurement.
- **§4 single-writer, benchmark-candidate protocol:** already practice (ledger, queue, HIL lock).
