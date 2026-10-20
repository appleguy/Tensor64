# Luna task: fold this week's measured N64 facts into the n64-research skills (2026-10-19 18:3x PDT)

Delegate task (Codex gpt-6-luna high) from the T64 Co-design Lead (`t64-codesign`); item from the z-agent Lead's O-052 owner-asks
sweep ("Locate, improve, and maintain N64 reference skills and source mirrors"), relayed by the T64 Lead. Receipt to me is
authorized: finish by writing the zd result file this tab was given (no herdr message, no selector). Timebox ~60 min. No console,
cart, USB or serial access.

## Target
`/Volumes/NVM/n64-research` (local-only git repo: commit locally, NEVER push; read its `AGENTS.md`, `skills/README.md` and
`skills/EVIDENCE_AND_PROVENANCE.md` first and follow them). The 45 skills in `skills/` were last updated 10-10 (d0c6e86). The
mirror side (n64brew human mirror) belongs to the T64 Lead: do not touch mirror/corpus files.

## Do
Add a short dated "Measured on the physical console (2026-10-1x)" section to each relevant skill (`n64-pi-dma-analysis`,
`n64-summercart64`, `n64-rdram-and-ri`, `n64-rsp-and-sp-dma`, `n64-cache-and-dma-coherency`, `n64-cartridge-streaming-engram`,
`n64-physical-measurement`, `n64-benchmark-rom`, `n64-libdragon-development`, `tensor64-codesign`; others only if clearly
relevant). Each fact: one line, the number with units, the label (MEASURED-PHYS / SIM / ANALYTIC / HYPOTHESIS), the date, and the
evidence path in the Tensor64 repo (`/Volumes/NVM/AI Coding Projects/Tensor64/...`; private captures under
`/Volumes/NVM/Tensor64-Private/...` by path only: never copy private or restricted file contents). Read the evidence yourself
before writing a number; if two sources disagree, write both with paths. Sources to mine (Tensor64 `docs/research_notes/` unless
noted): `2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md` (SOL5 439.8 ms/token and stage walls),
`2026-10-17_sd_measured_v1.md` + `2026-10-17_sd_streaming_probes_v1.md` (SD 512 B random read p50 793 us / p99 839 us,
multi-sector amortization, PI DMA and SD IO fully serialize: 0% overlap), `2026-10-19_capacity_candidates_pareto_v2.md` and
`2026-10-16_rdram_memory_floorplan_and_lifecycle_v1.md` (RDRAM budget, streaming bank cost ~2.18x pure MAC, PI bytes per token
ceiling; find the "7.6 MB" figure and say exactly what it is), `2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md` (INT4 GEMV 120.7
MMAC/s = 24% of 500 M MAC/s vector-issue peak), `ULTRA_DECISION_LEDGER.md` (dated physical findings), and today's console
lessons in `2026-10-19_codesign_lead_cursor.md` LOG 17:08-18:3x:
- PI DOM1 timing 5/5/15/1 applied before `dfs_init`/boot `dma_read` hung ROM 2; libdragon `dma_wait` has no timeout (receipt
  `2026-10-19_probe_rom2_build_receipt_v2.md`); applying it only around measured transfers fixed it (MEASURED-PHYS 18:2x).
- A DFS asset's cart address depends on code size: any expected value derived from an aligned window inside a DFS file must be
  computed from the linked ROM (`2026-10-19_probe_rom2_build_receipt_v3.md`).
- libdragon RSP crashes (`__rsp_crash`: interrupts off, ucode crash_handler, crash console, `abort()`) do not reach CPU-exception
  crash recovery and wedge the console until a physical Reset (ROM 1a v2b, 18:0x).
- `sc64deployer debug` stops on stdin EOF: keep its stdin open (stdin=PIPE) when run from a non-interactive harness (9a52012).
Add to `skills/README.md` a one-line "last measured-facts update" note. Keep every skill's existing structure and length budget.

## Rules
In n64-research: small local commits (`git commit -m "..." -- <paths>`), never push, never rewrite history. No Tensor64 repo
changes except, at the end, writing the zd result.json (commits, skills touched, facts added count, <=800-char summary, and any
contradictions you found between sources).
