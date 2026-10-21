# SOL10 brief: composed memory schedule of the picked model families on the real N64 (Tensor64, 2026-10-20)

DRAFT, not dispatched. Owner selector 2026-10-20 ~5:05 PM PDT: launch after SOL8 or SOL9 closes; fleet-wide cap of two live
ChatGPT threads (owner ~5:1x PM). From the Tensor64 Co-design Lead (`t64-codesign`, Claude), sent through z-agent's ChatGPT
dispatch. You are GPT-6 at High, with the private repo appleguy/Tensor64 and the Mac Pro through Desktop Commander (device
Scotts-Mac-Pro.local). Canonical checkout `/Volumes/NVM/AI Coding Projects/Tensor64` (main); the physical N64 + Expansion Pak
+ SummerCart64 is reachable from there.

## Why
Your SOL7 closeout (`docs/research_notes/manual_sol_20261020/sol7_architecture_closeout.md`) recommended validating the real
end-to-end token schedule of an SD-Engram / cartridge-streamed candidate on the incumbent SOL5 kernels. Part of that already
exists, so this brief narrows it to what is still unmeasured.

## Already measured (MEASURED-PHYS; residual = (measured - SIM) / measured; SIM v2.3)
Source: `docs/research_notes/2026-10-19_capacity_candidates_pareto_v3.md` (held-out table and picks). Every family passed a
component-level held-out run on its own probe ROM:
- A Engram on SD, H=8 reads/token: SIM 446.59, measured 440.05 ms/token (-1.49%) (`benchmarks/n64/heldout_rom_a_x6_sd_v1/`).
- B resident width f1344: -2.19%. C MoE slot-resident: +4.7% to +6.7% (SIM optimistic) (`benchmarks/n64/heldout_moe_v3/`).
- D ping-pong 3x2 ring with PI-streamed groups: SIM 542.0 vs 492.4 (-10.07%, SIM pessimistic on exposed PI wait)
  (`benchmarks/n64/heldout_x5_pingpong_v3/`).
- SD: 512 B random read 793 us p50; 7 contiguous sectors 1.46 ms; **SD reads and PI DMA cannot overlap on the cartridge bus
  (0% realized; an SD read issued during a 64 KiB PI DMA waits for it)** (`docs/research_notes/2026-10-17_sd_measured_v1.md`).
- Overlap and ring (W7, `docs/research_notes/2026-10-20_w7_overlap_results_v1.md`): CPU stages overlapping RSP GEMV -38.6
  ms/token; PI-interrupt-chained ring -22.8 ms/token, strict-verified 24/24.
- RDRAM: PI landing in the same bank as the RSP's read slab costs SP DMA ~2 points more; VI scanout taxes everything 2-7%
  (`docs/research_notes/2026-10-20_rdram_physical_answers_v1.md`).

## What is not measured: the composed picks
The picks combine components that were only measured separately. The interactions SIM models but no console run has checked:
1. **D pick `D_pingpong_g3_3_3_f1024_engram_6x_sd_ring_cr`** (SIM 687.2 [638, 886] ms/token, 6,825,520 B RDRAM): ring PI
   streaming and the SD Engram reads share the cartridge bus and serialize. Where do the 8 SD reads go in the ring schedule,
   and what does that cost?
2. **B pick `B_resident_f1408_engram_6x_sd`** (SIM 534.7 [496, 641], 7,452,224 B): near the strict RDRAM limit
   (7,597,480 B); arena lifetimes and placement under real allocation.
3. (optional) **A pick `A_engram_sd_14x`** (SIM 454.5 [426, 550]): table size 14x changes SD locality, not the read count.
The frozen SIM predictions are in `codesign/results/capacity-candidates-v3/predictions.json` (ignored symlink to
`/Volumes/NVM/Tensor64-Private/working/codesign-results/capacity-candidates-v3/predictions.json`; sha256
6825de88a7737521846ca4bd228a955ba79785585a3fe8d792cbd85cb656fffe; generator `codesign/tools/capacity_candidates_v1.py`).

## Sibling threads (read their results first)
SOL8 (CPU stages of the SOL5 decoder, `benchmarks/n64/sol8_cpu/`, `manual_sol_20261020/sol8_*`) and SOL9 (RDRAM physical
behavior, bank placement and timing, `benchmarks/n64/sol9_rdram/`, `manual_sol_20261020/sol9_*`) ran before you. Use their
committed MEASURED-PHYS rules (CPU-stage costs and overlap, bank placement of DMA landing slots) in your schedule design and
cite the commit. Do not rerun their experiments.

## Target
For D (first) and B: a decoder-shaped probe ROM that runs the candidate's real per-token schedule (synthetic weights are fine;
shapes, bytes, reads, arena layout and ordering must match the candidate), strict-verified against a host oracle, measured on
the console, scored against the frozen SIM row. Pass = |residual| <= 10%. Also: your own schedule design for the shared
cartridge bus (where SD reads go relative to ring loads, batching contiguous sectors, bank placement of PI landing slots), with
its own frozen whole-token forecast, and the measured gain over the naive order. Report per-stage waits (PI, SD, SP DMA, CPU,
RSP), bytes/token per bus, RDRAM high-water, median and p99 token time.

## Method rules (same as SOL8/SOL9)
- Read first: `AGENTS.md`, `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`, `docs/REPOSITORY_WORKFLOW.md`,
  `.agents/skills/{physical-evidence,codesign-provenance}/SKILL.md`,
  `/Volumes/NVM/AI Coding Projects/z-agent/.agents/skills/z-agent-tensor64-hil/SKILL.md`, and from the local-only corpus
  `/Volumes/NVM/n64-research/skills/{n64-summercart64,n64-pi-dma-analysis,n64-cartridge-streaming-engram,tensor64-codesign}/SKILL.md`
  (read, never copy).
- Freeze your predictions before each console run (commit; quote the sha). The SIM row is already frozen; do not change SIM.
- Console only inside `sc64_session`; `sc64_reserve.py reserve --who sol10 --minutes <=60`; >= 60 s between sessions; <= 15 min
  per session, <= 12 per turn; VI off; on a crash or AUX failure stop and tell the owner.
- Work only in `benchmarks/n64/sol10_memsched/` and `docs/research_notes/manual_sol_20261020/sol10_*`; `git commit -- <paths>`;
  push to main; scratch `/Volumes/NVM/AI Agent Runtime/tmp/sol10/`; captures `/Volumes/NVM/Tensor64-Private/working/sol10_memsched/`.
- Results `sol10_results.md`, every number labeled MEASURED-PHYS / HOST / SIM / ANALYTIC; failed runs kept.
- Turns with a commit, done/next/blocked and a **Next** button; (over)write the zd result file each turn.
