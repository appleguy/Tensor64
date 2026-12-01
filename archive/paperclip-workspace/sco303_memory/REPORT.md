# SCO-303 exact-shape memory ledger — HOST / ANALYTIC, 2026-10-31

Decision: none of the three levers is fit-qualified. Start with context 128, streamed rank-128 head and one expert bank for the smallest candidate build; it still needs at least 20,976 B removed from the A2-anchored scenario, plus all new or overlapping allocations reconciled. Do not freeze a tokenizer or sacrifice context based on this estimate. This result lacks independent review. No console, model, GPU or web review was used.

## Shape and provenance

Champion draft: d=512, 16,384 vocabulary, rank-128 untied head, 5 groups × 2 physical layers, 2 loops, shared-loop KV, 10 top-1 experts/layer, expert width 640, shared FFN width 704, Engram v2. Trainer maximum is 512; 128/256 here are explicit runtime experiments, not a change to that design. Source repository HEAD observed `5caa52058b368c550d3217d4b67384751efdc144`; other work is concurrent and dirty. Freeze packet SHA-256 `7e1086dd8a06510b439c9221119e04316a03c407006c8d796a6e397ac4c1ca3e`; match plan `9665c4936d0bb612429d8d0ac7e8f65d58145714616e365dfea222df4c428162`; capacity.py `ba09180b373b279e0636563eb08764fabf81b5bccd622cf81113d18b180025d1`. Sources: `experiments/teacher_transfer_v1/lightning16k_freeze_packet_draft_v1.md` § memory, `docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md` §6c, and `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/night-20261027/tick-multipos/RESULT.md` (current SHA-256 `bf236e5d49958f5e450163bbbe9b7268827fd0905a748c3c300c914639d02a61`; freeze packet cites earlier matrix version `7401f8ba2addcff445478a94406165773dd830116cd26faced43ecc5e9432ee5`). `codesign/event_sim/capacity.py` is a dense geometry estimate, not this exact MoE/Engram linker map. Physical A2 high-water is a different workload; derived rows below are ANALYTIC, not a new PHYS measurement.

## Lifetime and allocation ledger

| Allocation | Candidate size / lifetime | Qualification |
|---|---|---|
| ELF text/rodata/data/bss, boot/runtime/heap, stack high-water, framebuffer, tokenizer, alignment | **Unknown**, lifetime throughout or phase-dependent | No exact candidate ELF/map/export/allocator trace. Do not add Q1 proxies to A2 high-water as independent charges. |
| Resident model weights | 163,840 B, model lifetime | footprint inventory, not proven disjoint from static sections. |
| Core stream double buffer | 2,625,408 B, prefetch through layer compute | Modeled; exact lifetime and alias with head/other DMA unproven. |
| Expert staging | 990,720 B double, 495,360 B single, expert fetch through consumption | Single bank can change overlap/stalls; cannot assume capacity or rate without actual schedule. |
| KV | 348,160 B at 128; 696,320 B at 256, persistent | 10 layers × context × 272 B, including FP32 scale convention in A2. Alternate 256, 655,360 B excludes scale banks. Do not add this again to A2 anchor. |
| Head A+B | 1,089,792 B resident, or streamed with **unknown live chunk/buffer** during output | Backing copy required in both; reuse of expert/core staging requires proven completion and aliasing. |
| Input lookup | 272 B nominal, transient | Actual DMA alignment and placement unknown; 16K row-packed embedding backing = 4,456,448 B. |
| Engram | 189,440 B allowance in anchor delta; actual projection, scratch, SD buffers unknown | Not exact allocation; Engram projection storage and staging remain unresolved. |
| Transaction staged + rollback | all concurrent rings × speculative steps × row payload, plus undo and metadata | N4 Python keeps old Row references, not necessarily copied payload; C design is absent. Conservative copy-undo payload is 2 × steps × sum(row bytes), in addition to committed KV. All carries, routes, Engram, draft, tags, indices, alignment and atomicity storage remain unknown. No unpriced rings. |

Candidate nominal timeline: token lookup → layer prefetch/compute and KV writes (possibly concurrent core/expert staging) → Engram service → head output → commit/abort of all state. Real speculative journal rows and retained overwritten rows may coexist across all of these phases. Neither treating this inventory sum as a peak nor overlaying buffers without a traced lifetime is valid. The standalone guard `audit.py` reserves staged and copied undo for **every supplied ring**, requires an explicit complete ring inventory and measured evidence flags, and fails closed for missing proof. Its booleans are caller attestations, not verification of their truth.

For illustration only, if each of 10 layers uses two K/V rows of 136 B (128 INT8 payload + 8 B scale per row), committed KV is 2,720 B/position and staged plus copied undo is 5,440 B per speculative step: 43,520 B at 8 steps. This reflects the 272 B/layer/position analytic convention, not a measured N4 C layout. Undo can instead hold references to existing data if actual lifetimes, overwrite handling and target memory ownership prove that safe; Python object overhead cannot be translated into N64 bytes. Multi-group/unshared layers, carries, tags and all other state increase or change the inventory. The joint coordinator covers synchronous K/V rollback only, not crash/concurrent atomicity or whole decoder state.

## Candidate comparisons (all analytic, not fit verdicts)

| Lever | A2-anchored RDRAM | Gap against 7,597,480 B | Consequence |
|---|---:|---:|---|
| 128 / streamed factors / single expert bank | 7,618,456 | +20,976 | 14,795,024 PI B/token nominal; unresolved head chunk and journal may add bytes. |
| 256 / streamed factors / single bank | 7,966,616 | +369,136 | Need at least this much net lifetime reduction; moving a buffer into head phase is only valid with proven no-overlap. |
| 128 / tied 16K rank-128 factors / single bank, streamed | **unknown** | unknown | Source has factorized tied embedding; cart backing model 59,789,824 B, but input factor-row fetch, temp, ABI and quality are unpriced. Previous resident/double screen 9,203,336 B; no subtraction is a verified peak. |
| Alternative 8K dense tied input/output | **unknown** | unknown | Cart backing model 60,813,568 B; resident/double screen 10,227,080 B. Streamed buffer schedule, tokenizer migration and matched quality unknown. |

Reference 256/resident/double 9,551,768 B (+1,954,288); 128/streamed/single formula `7,924,104 + 189,440 + 272 - 495,360`. These are additive scenarios: source anchor is a PHYS high-water for A2, while deltas are analytic, not exact allocation peaks. Never add the journal hypothetical to this number as if all existing scratch is known disjoint.

Cartridge fail-closed: effective ROM plus save envelope ≤66,977,792 B. 64,246,272 B is an incomplete conditional backing estimate; competing builder-based estimates are 67,948,672 B without separately charged head, or 69,038,464 B with it. These disagree on package boundaries and Engram projections; none proves fit. Require actual image plus reserved save and mapped sections, alignment, prefix, USB-window exclusions and every backing asset. SD is separate: 433,698,816 B analytic packed15 with prefix; not a verified image.

## Reproducibility and next experiment

Run `python3 sco303_memory/audit.py` and `python3 -m unittest discover -s sco303_memory -p 'test_*.py' -v` from this workspace. Three CPU tests cover scenario arithmetic, exact limit boundaries, missing proof and an additional charged ring. They verify this small arithmetic guard, not a decoder or fit. N4 coordinator's 8/8 is an existing HOST fixture result, not repeated here.

Smallest next experiment: build a **CPU-only synthetic exact-shape deployment-layout input**, with pinned architecture, fixed placeholder packed assets/section sizes, runtime link script, explicit 128-context single-bank stream-head configuration and complete per-ring/state inventory; emit actual linker map and image section offsets, plus allocation start/end events through lookup, layer, Engram, head and commit/abort for staged depths 0 and 8. Identify actual stack/heap high-water with instrumentation; include rollback, DMA alignment, complete asset backing and USB/save reservations. Run the guard on the resulting measured peak, rejecting missing or overlapping ranges; compare the same build with 256 context and the tied-head option only once each ABI is specified. This is a proposed input/build, not an existing candidate ELF, no physical run, and no throughput claim. A real decoder build and PHYS end-to-end generation remain necessary for the convention-demo goal.

## Decode table placement (owner 2026-11-03 16:39Z, recorded 2026-11-04)

Owner directed that the tokenizer decode table be stored in SC64 to save RDRAM. Recorded in `docs/research_notes/2026-11-04_tokenizer_decode_table_sc64_placement_v1.md` (project), `experiments/teacher_transfer_v1/tokenizer_lab_v1/SC64_DECODE_TABLE_PLACEMENT_20261104.md` (lab), and the slice 03 `SPEC.md` Findings anchor (canonical main). Layout consequence for the champion-shaped build: the selected student's BE decoder table (163,824-169,634 B; 28 B header + 65,540 B u32 BE index + raw vocab) is inventoried in the ROM/SC64 section list and the ROM-image cap arithmetic (<=66,977,792 B with save envelope), and is excluded from the RDRAM high-water estimate. Per-token decode traffic (~10-20 B) is negligible against 14,795,024 PI B/token. Tables remain decoder-only and unlinked; no ROM built by this record.

UNCLEAN residuals: 178 legacy train and 4 validation locked-evaluation hits unresolved; 297 train and 2 selection lexical candidates excluded without independent disposition; semantic/near-duplicate/source-family and SFT all-turn scans incomplete. Never train on or score lockbox. No data accessed in this work.

## SCO-303 byte-freeze baseline (pre-change 8K g3l2, 2026-11-04)

Pre-change reference build of the 8K default g3l2 (dense F1344, standin Engram, no MoE) at canonical `1d6e5272`, output root `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/sco303_pre_g3l2`:

- `rom_build_id`: `t64rom1:x5v6g3l2f13447bc6271fba8a6018d4`
- `rom_sha256`: `f42e49dddb3de06156ca0f17e1ad28b71170d61c98320e913f2c17aa5bc6d057`
- `rom_bytes`: 10,895,360; `rdram_estimated_bytes`: 7,093,696; cases p5_steady, p5_sd8_hold_steady, p5_sd8_sched_steady.

Any post-edit g3l2 rebuild must reproduce this build ID and ROM sha256 exactly (byte-freeze proof that 8K default builds are untouched by the 16K/ctx/MoE-joint work).

## SCO-303 byte-freeze receipt (post-change 8K g3l2, 2026-11-05)

Post-commit-1 rebuild of the same default g3l2 at canonical `b942eeb5`, output root `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/sco303_post_g3l2`:

- `rom_build_id`: `t64rom1:x5v6g3l2f13447bc6271fba8a6018d4` — **exact match** with pre (fingerprint of all staged sources + compat-pinned keys unchanged).
- `rom_sha256`: `f08ac271a005c5a3f81efeffa4cab87739f31ecc67460d807fa09582d3b55727` — differs from pre `f42e49dd...`.

Diagnosis of the raw-sha difference (not a functional change):
- Every loadable section (`.intvectors`, `.text`, `.rodata`, `.data`, `.sdata`, ...) is identical in address and size between pre and post.
- Every asset hash is identical (`engram_proj`, `prompts`, `x5_resident`, `x5v6_core_0/1/2`); only the Makefile and builder_script source hashes differ, both of which are compat-pinned for the non-overlap/non-wcheck g3l2 build ID and are metadata, not ROM content.
- The sole content delta is DWARF `.debug_str`/`.debug_line`, which embed the absolute staged build path. Because the two output roots are named `sco303_pre_g3l2` vs `sco303_post_g3l2` (3 vs 4 chars), the debug strings differ and the ELF file grows 16 bytes, shifting every asset `rom_offset` by +16 and thus changing the raw image bytes positionally from the ELF tail onward.
- Debug-stripped ELF is **byte-identical**: sha256 `d7ddec031a2d6b1ce7ddd007b66aec7d9970e31ce76223235988bffa8835bfa0` for both pre and post.

Conclusion: the 8K default build is functionally untouched by the 16K/ctx knobs — build_id, all loadable bytes, and all asset bytes are identical. The raw ROM sha256 is **not** a stable byte-freeze invariant across differently-named output roots because DWARF debug info embeds the absolute build path; the correct invariants (build_id + stripped/loadable bytes + asset hashes) all hold.
