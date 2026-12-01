# Falcon pause checkpoint — 2026-11-21

Owner order: pause Falcon work, Tensor64 Lead focuses on optimizing the 25M Pebble model.
This is a resume record, not a close: nothing deleted, no branches or worktrees removed, no commits reverted by this pause.

## What was live at pause

Nothing running. No Falcon process on the host, no pending Web send, SC64 unheld (`/dev/cu.usbserial-SC64A9NQ69` free at check time).
All four lanes had already landed and exited.

## Retained best state (resume from here)

- **pump3 retained**: mean 9.020 s/token, median 9.021, parity 32/32 token IDs + CRCs, commit `878baa18d`.
  9.15% better than pump1. Lane dir `web-runs/t64-falcon-pump2-20261120`.
- Design doc for the advanced-quant direction: `docs/research_notes/2026-11-20_falcon_advanced_quant_plan.md` (`5c710f64f`).
  Lane dir `web-runs/t64-falcon-advquant-20261120`.

## Rejected, reverted, do not retry as-is

- **sched1 early-K**: 32/32 parity but slower — mean 9.298 / median 9.142 vs pump3 9.020/9.021. Reverted `2686d1360`, trace `4f03dd9ae`.
  Lane dir `web-runs/t64-falcon-sched-20261120`.
- **slab2**: 32/32 parity, mean 10.288 / median 10.052 vs pump3 9.020/9.021. Reverted `8180aeefd`, budget `9c31c447b`.
  Lane dir `web-runs/t64-falcon-slab2-20261120`.

## The paused next slice

Had been queued on the Falcon Web Extra High thread: instrument slab-ready vs consumer-start in head-0 mamba, then move one SD/PI request into the idle window. Not sent; do not resume without the owner.

## Bead state

- `b-5fbif` (umbrella, P1, owner-order) → deferred with pause comment.
- `b-5fbif.26` (Falcon W8 head, SD stalls and RSP) → deferred with pause comment.
- `b-5fbif.8` was already deferred (web-anthropic-credit) before this pause.

## Resume condition

Owner lifts the 25M priority. Then: re-read this file, confirm pump3 `878baa18d` still builds, and restart from the paused sched1 instrumentation slice rather than the two reverted experiments.
