# Pipe: pipeline and hazard-level scheduling tools for the CPU (VR4300) and RSP (plan v1 + upstream scan)

t64-codesign, 2026-10-22 15:4x PDT. Checked upstream 2026-10-22 (web searches + one page fetch; labels REPORTED until a primary
source or our own run confirms). Names: **Tick** = event-based simulator (`codesign.event_sim`); **Sum** = older analytical
simulator; **Pipe** = this tool (instruction-level pipeline and hazard model plus scheduler).

## Owner ask (verbatim, ~3:4x PM PDT)
"My bet is that from here on out, we should focus exclusively on refining and using the event-based simulator, but I'd be open to
the idea that the analytical simulator has a continued role. For now though, let's not focus on tuning the analytical accuracy
further. Instead, in addition to the event-based simulator, we also should work towards systems / tools that help us tightly
schedule operations - pipeline and hazard-level optimization in the CPU and RSP microarchitecture - which might be an additional
level of fidelity the event-based simulator supports, or if necessary, a separate tool."

## Decisions (reversible; mine)
1. **Sum is frozen.** No new Sum fitting or accuracy work. Existing Sum files stay as history; the panel brief tells models not to quote Sum numbers.
2. **Pipe is a separate tool that feeds Tick**, not a new Tick fidelity level. Reason: Tick replays macro events with measured
   durations (what overlaps with what); Pipe needs instruction streams, register dependencies and cache state, and is validated
   differently (cycle counts of a kernel, not a token wall). Keeping them apart leaves Tick small. The interface is one table:
   `kernel -> {cycles, stall breakdown by cause, issue pairs}` that Tick reads in place of "ares + correction" RSP durations and
   measured CPU stage durations, with a label per row. If Pipe's results prove inseparable from Tick's schedule (e.g. DMA stalls
   the RSP mid-kernel), a Tick fidelity level can be added later; the table is the seam.
3. **Rank before building (WP0).** Prior work puts the RSP GEMV hot loop at 0.87 VU ops/cycle with ~5% stalls (EMULATOR), i.e.
   about 4% scheduling headroom (ANALYTIC, ledger 11:5x 10-22). The CPU spends ~358 ms/token and the RSP ~472 ms/token
   (Tick, fast PI, CDB3): the CPU's compiled C kernels may hold more slack than the RSP's hand-written loops (HYPOTHESIS). WP0
   ranks every CPU and RSP stage by (ms/token) x (gap to the pipeline-ideal cycle count) before any model is built.

## Upstream scan (primary sources first; nothing found that we should adopt wholesale)
| Candidate | What it offers | Finding (checked 2026-10-22) | Decision |
|---|---|---|---|
| n64brew wiki "Reality Signal Processor/CPU Pipeline" (https://n64brew.dev/wiki/Reality_Signal_Processor/CPU_Pipeline) | software-visible RSP rules | REPORTED, extracted by a small model: SU+VU dual issue; branch delay slot never dual-issues; 8-byte alignment for a branch target pair; VU register writes have 4-cycle latency, `lw` and `mfc0/mfc2/cfc2` 3 cycles, other SU writes 1; store exactly 2 cycles after a load stalls; branch = 3 cycles; no dual issue when the first op writes a vector register the second touches; VCO/VCC treated as read+write; VRCP/VMOV-class single-lane bug. Page cites no tests. | USE as rule source; re-derive each rule against SGI RSP guide pp. (corpus) and against ares + console before trusting |
| ares (our fork, branch t64-rsp-profiler, a776c509) | RSP interpreter with per-op profiler | MEASURED vs console: per-command RSP time -3..-5% (EMULATOR), frozen correction predicts unseen A2 shapes +0.26%/token; pairing/stall counters exist | USE as first backend and oracle for correctness (byte-exact tile checks) |
| CEN64 (https://github.com/n64dev/cen64) | RTL-level N64 simulator incl. VR4300 and RSP | search results only: described as cycle-accurate; project inactive, one package reports a compile failure | CROSS-CHECK candidate for the VR4300 side only if the build works; not a base (HYPOTHESIS: not read) |
| Instruction schedulers (llvm-mca, CP-SAT, list scheduling) | generic | no VR4300 or RSP machine model exists; none found for RSP microcode; CP-SAT (OR-Tools 9.15) already shortlisted in the 10-20 survey for schedule search | USE CP-SAT or exhaustive search for small loop bodies; llvm-mca not applicable without a model |
| Any ready-made RSP/VR4300 pipeline scheduler | - | none found in two searches | BUILD (small): this is the demonstrated gap |

## Pipe design (v1)
- **Input:** a disassembled basic block or loop (objdump of the real ELF, or RSP IMEM image) with an entry state (register
  ready times, cache state, DMA FIFO occupancy as an input constant).
- **RSP model:** in-order, dual-issue pairing rules, per-register ready times (4/3/1 cycles), VCC/VCO/accumulator dependencies,
  branch bubble, store-after-load rule. Output: cycles, per-cycle issue/stall cause, pairs.
- **VR4300 model (WP3):** single-issue in-order five-stage pipe with interlocks (load-use, multi-cycle mul/div, FPU latencies,
  branch delay), I-cache (16 KiB, 32 B lines) and D-cache (8 KiB, 16 B lines, direct-mapped) hit/miss from an address trace, DMA
  non-coherence modelled only as explicit flushes. Output as above, plus cache-miss attribution.
- **Scheduler (WP2):** reorder a block under (a) data/flag/accumulator dependencies, (b) byte-exactness (the existing host tile
  check is the correctness gate; the 2026-10 ares experiment that moved loads between VEQ/VMRG/VADD produced 474 mismatches, so
  correctness is checked before any speed claim), (c) alignment of branch targets. Search: exhaustive for <= ~24 instructions,
  CP-SAT beyond; emits the reordered assembly.
- **Language:** Go for the model and CLI (fleet default); OR-Tools CP-SAT has no Go binding, so the scheduler step may stay Python
  with a stated reason. Decide at WP2.

## Work packages and finish lines
| WP | Work | Finish line (verifiable) |
|---|---|---|
| WP0 | Headroom ranking of every CPU and RSP stage | table in this folder: stage, ms/token (Tick traces, MEASURED-PHYS), instruction count, pipeline-ideal cycles, gap; top 3 targets named |
| WP1 | RSP static model + validation | predicts cycles of >= 4 held-out RSP kernels (not used to set rules) within 5% of ares and within 10% of console per-command RSP time; failures kept |
| WP2 | Scheduler on one hot RSP loop | reordered loop passes the byte-exact tile check, ares cycles drop, then a strict console run shows the ms/token change; Tick prediction frozen before the run |
| WP3 | VR4300 model on the top CPU target from WP0 | predicts that function's measured stage ms within 10% held-out; then a rescheduled/hand-tuned version measured on the console |
| WP4 | Feed Tick | table consumed by Tick; Tick held-out token prediction not worse than with the old inputs |

## Constraints
No console time for WP0/WP1 (host and ares only). Console runs follow the normal HIL lock and strict verifier. Delegation while the
Claude brake holds (until Fri 2026-10-23 04:00 PDT): local models, agy Gemini Flash (one job), ChatGPT Web within the fleet cap of
2 live threads. n64-research stays local-only.
