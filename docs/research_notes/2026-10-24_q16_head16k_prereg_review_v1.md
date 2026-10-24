# Review: ChatGPT Q16 KD pre-registration packet and 16K head handoff (t64-codesign, 2026-10-24 PDT)

Inputs (read-only, proposals until re-read against the repo): zd `20261024-092915-3251` (`Q16_KD_PREREG_FINAL.md`, scorer, disjointness gate) and zd `20261024-092928-97bb` (`head16k_tick_and_hardware_handoff.md`, `trainer_quality_handoff.md`, `trainer_comparison_prereg_v1.json`), under `/Volumes/NVM/AI_Agent_Runtime/state/zd/`. Both were mailed to t64-training by me as input before this review. Nothing here is frozen; labels: HOST = checked on the Mac, ANALYTIC = arithmetic, SIM-TICK = Tick, no MEAS-PHYS or GPU result exists for either.

## Verified by me (re-run or re-read)
| claim | result |
|---|---|
| 16K tokenizer SHA 69582074...17ed8a | `shasum` of `t64_qwen_mix_16384.tokenizer.json` matches |
| heldout candidate SHA a151d87a... and exact-once plan SHA c1256290... | both match; plan policy `Q16_BPB_256_CHUNK_RESET_EOS0_BOS_NO_EOS_TARGET_v1`, tokenizer SHA matches |
| G1 disjointness: 0 ordinal and 0 exact-content hits vs 3,675,792 train entries | receipt read (`mode G1_VIEW_ONLY_NOT_Q16_EXPORT`); valid for the G1 view only, as the packet says |
| repo exporter cannot emit Q16 | `experiments/t64_quality/export_view_slice_v1.py:199-201` requires vocab 8192 and `:1106` writes 8192 |
| 8 packet tests pass | `test_q16_packet.log`: Ran 8 tests OK (synthetic CPU only, no model forward) |
| head storage ledger | recomputed: A 33,024 B, B 1,056,768 B, tiled E16 4,227,072 B, row-gather E16 4,456,448 B (272 B/row); A2 8,388,608 / A3 2,162,688 / A9 10,551,296 parameters |
Not re-run: the 4,421-window / 1,003,132-target counts (only the plan header was checked), the 7.42% token saving, the SIM-TICK 824.6-827.1 ms figure (not Tick output of this task).

## Apply / reject
| finding | verdict |
|---|---|
| Q16 needs new Q16-ROOT / SELECT / EXPORT builder stages; the old exporter is not a fix | APPLY: this is the shared blocker for both packets; owner t64-training |
| Exact-once scorer policy (256-token reset segments, BOS=EOS 0, no EOS target), stop conditions, heldout hash | APPLY as the single heldout and scorer for every Q16 comparison, including the head trial |
| KD arms C0/K0/C1/K1/E0/C2/K2/A0/P0, 64 updates x 131,072 positions, seeds 1996/1997 | APPLY as the KD screen design; thresholds are the packet's proposals, not owner policy |
| Head decision SEPARATE_INPUT128 (A9) first, TIED128 (A3) as challenger; no PI win claimed | APPLY as a trainer comparison, not a deployment choice; matches the probe (head linear in rows) and A34 |
| Tick v3 head16k event sidecar | KEEP AS BACKLOG: spec only, every new duration is UNKNOWN; implement only after a physical input-row probe exists |
| Head trial budget 20/80/200M bytes, 8 arm-seeds, 48 GPU-hours cap | HOLD: ANALYTIC, not admitted, and about 5.6x the KD screen exposure (200M bytes ~ 46.7M tokens vs 8.39M positions) |

## Conflicts to reconcile before any freeze
1. Seeds: KD packet 1996/1997, head packet 42/1337. Recommend 1996/1997 everywhere (the cache, trainer rev and band in the cursor TRIGGERS use 1996).
2. Heldout and metric: head packet defines its own paired bootstrap and "same heldout documents"; use the KD packet's 1,024-document candidate and exact-once scorer so BPB is comparable across both.
3. Exposure units differ (labelled positions vs original UTF-8 bytes). One unit per freeze; recommend bytes for cross-tokenizer comparison (bits/byte) and positions only inside the KD screen.
4. GPU: both want the single admitted 4090; wrx-lead owns admission and order. Neither is queued.

## Next pre-registration step (mine)
Draft `Q16 trial pre-registration v1` merging the two: shared tokenizer, shared heldout + scorer, one seed pair, one exposure unit, arms from both with the head arms A2/A3/A9 plus the matched 8K anchor A0, stage gates, and an explicit dependency on the Q16-ROOT export. Hand it to t64-training only after it is written; nothing is frozen until then. Not started in this note.
