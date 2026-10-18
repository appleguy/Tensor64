# Handoff: SD / cart-SDRAM streaming physical probes (Luna, 2026-10-17, owner-approved "probes now")

Question: can microSD capacity or PI-streamed cart-SDRAM weights add quality at >= 1.5 tok/s? Background,
measured numbers and the three candidate designs: `2026-10-17_glm_full_bounded_prompt_v1.md` (Q1) and
`2026-10-16_engram_capacity_recommendation_v1.md` §3. Existing code: `benchmarks/n64/sd_engram_probe.c`,
`benchmarks/n64/sc64_sd_engram.{c,h}`, `docs/research_notes/2026-10-11_physical_sd_pi_acceptance_and_engram_frontier.md`.

Hardware rules (mandatory): every console operation inside `scripts/sc64_lock.py` `sc64_session(...)` per
`docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`; `t64_crash_recovery_install()` first line of each ROM main();
recover with `scripts/sc64_console_reset.py`. Never write to the microSD card; read-only SD access. Cart
SDRAM writes are allowed only above the deployed ROM/table regions you are probing. If the lock is held by
another agent, wait (bounded) and report; never break it. No GPU / WRX80 work.

Probes, in order (each: ROM build ID + SHA, raw telemetry dump, a JSON receipt under
`benchmarks/n64/results/physical-sc64/sd-streaming-20261017/`, MEASURED-PHYS labels):
- **P-A contended SD:** random 512 B sector reads (N>=2,000, seeded LBAs over >=1 GiB of the card) while
  (i) RSP runs a sustained GEMV loop and (ii) PI DMA streams cart SDRAM -> RDRAM continuously. Report
  mean/p50/p99/max per condition vs isolated; also 8 reads issued back-to-back at "token start".
- **P-B SD -> cart-SDRAM background staging:** with ROM write-enable set correctly (root-cause the earlier
  0x4000 failure from SC64 docs/firmware source first), stage 1, 4 and 16 MiB sequentially; report MB/s,
  whether CPU/RSP can compute meanwhile, and byte-verify via readback.
- **P-C PI weight streaming overlap:** double-buffered PI DMA of 256 KiB-4 MiB blocks while RSP computes;
  report achieved MB/s and RSP slowdown vs no-DMA baseline (RDRAM contention).
Finish: write `docs/research_notes/2026-10-17_sd_streaming_probes_v1.md` (table + per-design DERIVED
tok/s budget for: two-tier Engram, streamed experts, topic bank swaps) and stage only your files; commit
(end with `Co-Authored-By: GPT-6-Luna (Codex) <noreply@openai.com>`), push, stop. If a probe is blocked,
record the exact blocker and continue with the next.

## Addendum (2026-10-17 19:25, from GLM Full r1 triage)
- P-C should include Full's cheapest decision probe for streamed experts: a dummy continuous 1 MB/token PI DMA into a scratch
  buffer on the *deployed* 433 ms/token pipeline, measuring Δms/token. Δ <= 20 ms/MB keeps streamed experts alive; Δ >= 56 ms
  (the old slab-streaming result) kills them.
- P-A gating form: one 4 KiB SD read mid-token for 1,000 tokens of the deployed pipeline; pass if Δ < 20 ms and 0 FPGA errors.
