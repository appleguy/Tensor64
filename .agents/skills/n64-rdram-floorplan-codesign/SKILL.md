---
name: n64-rdram-floorplan-codesign
description: Budget N64 RDRAM live allocations, separate physical capacity from safety/stretch policy, and audit candidate memory layouts before implementation or training.
---
# N64 RDRAM floorplan and co-design

Physical Expansion Pak capacity is **8,388,608 B (8 MiB)**. The working strict high-water budget is **7,597,480 B**;
owner-authorized exploratory stretch is **8,357,228 B**, with the overshoot and recovery plan stated. Safety reservations are
policy and implementation choices, not missing physical memory. Never silently exceed physical capacity.

## Workflow
1. Read current `AGENTS.md`, `.agents/skills/codesign-provenance/SKILL.md`, the co-design cursor and the candidate's actual
   build manifest/map. Historical Falcon or resident-model layouts are not the current streamed layout.
2. Count concurrent code, data/BSS, heap/stack, KV, activations, quantization workspaces, DMA slots, outputs, graphics,
   telemetry and canaries. State exclusions; avoid counting the same arena twice or overlapping buffers with simultaneous
   lifetimes. Report physical bytes, strict margin, stretch overshoot and recovery levers separately.
3. Compute tensor/scale/header/alignment bytes from the exact packing implementation. Bit-width-only estimates omit
   metadata, padding and kernel workspaces. Distinguish RDRAM occupancy, cart image bytes and per-token transfer bytes.
4. For DMA buffers read the local corpus skills `n64-cache-and-dma-coherency`, `n64-vr4300-cache-management`,
   `n64-pi-dma-analysis`, and `n64-rsp-and-sp-dma`. Pin API, alias, length and completion boundary. CPU cache-line sizes,
   vector alignment and DMA constraints are distinct; there is no universal 64-byte hardware alignment rule.
5. Validate live high-water in an exact candidate build and, before adoption, its physical run. Unbuilt layouts are
   ANALYTIC; simulator layouts are estimates until bound to a map/manifest.

Known Tick qualification (2026-10-22): the same dense fast-v3 ROM `7bbe398a…` estimates 7,454,880 B but its strict capture
reports 8,126,704 B. Timing PASS does not validate capacity; the recorded build is in stretch. Reconcile linker/static
and live-heap lifetimes before trusting fit flags; never apply the 671,824 B gap as a universal correction. See
`docs/research_notes/2026-10-22_panel_source_corrections_v1.md` for exact artifacts and missing allocation fields.

## Tools and limits
`codesign/event_sim/README.md` documents **Tick** candidate accounting and evidence labels. Tick may refuse an unsupported
engine contract as well as a capacity excess; explain which. **Sum** and the historical
`codesign/tools/rdram_floorplan_visualizer.py` may help locate older layout examples but are not current exact layouts or
calibrated timing predictions. Do not quote their historical configuration tables as present guarantees.

Source/evidence: `docs/research_notes/2026-10-22_codesign_cutover_triage_v1.md`, the dated physical-result notes, and
`.agents/skills/t64-training-knowledge/n64_limits.md`. For primary hardware sources use
`.agents/skills/n64-reference-research/SKILL.md`; private source bytes remain in the local corpus.
