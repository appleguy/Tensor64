# SCO-175 — Engram-v2 sector and deadline replay

**HOST / ANALYTIC / PHYS-source / UNCLEAN.** This report describes host replay of public synthetic inputs plus service samples from previously recorded physical-console evidence. This task made no new physical or emulator observation.

## Plain-language result

Engram v2 is the candidate's hash-indexed lookup path. This host experiment compares a natural 34-byte row layout (`naive34`) with `packed15`, which places 15 rows in each 512-byte Secure Digital (SD) sector and leaves two padding bytes. Packed15 keeps every row within one sector in the exported layout. It removes row crossings in the tested fixture, but it does not establish that a complete candidate can hide the SD reads before its consumers need them.

The row packer validated 6,494 deterministic rows in each layout with zero wrong rows. It found 991 sector-crossing edge rows in the tested naive34 sample and zero for packed15; the exporter arithmetic counts 786,440 crossings over the declared full naive34 tables versus zero for packed15. The sparse fixture used 5,021 sectors for naive34 and 4,181 for packed15. Full-table storage is 427,827,200 bytes for naive34 and 429,504,512 bytes for packed15 because table alignment adds padding; packed15 is not a full-image byte-saving claim.

The finite-buffer replay covers 480 declared scenarios across repeated, changing, periodic and sector-edge token patterns. At least one consumer missed its assumed deadline in 220/240 naive34 scenarios and 184/240 packed15 scenarios. A second replay applies ordered historical service samples in 128 HOST scenarios; misses occurred in 35/64 naive34 and 15/64 packed15 scenarios. Those failures reject a blanket “fully hidden I/O” claim for the tested policies. The deadline and exposure budgets are explicit analysis assumptions, not measured candidate consumer times.

## Evidence and limits

- **HOST:** hash/index parity checks compared 8,192 canonical exporter hashes and 40,960 row indexes with zero errors. No checkpoint was loaded; there was no training or scoring.
- **HOST / ANALYTIC:** address generation, packing, sparse-sector contents, queueing, finite cache/row slots, enqueue order, readiness and consumer misses are deterministic fixture results. They are not model-quality results or an exact trained-candidate execution.
- **PHYS-source:** service samples come from one archived SC64A9NQ69 card/session at DOM1 `(5,5,15,1)`, with 200 recorded samples per service class. For the short-BRAM overlap class, the source summary is 217,620 / 217,903 CP0 Count ticks at p50 / p95, with 9,862 / 9,898 exposed ticks. These are source-domain observations replayed by the host, not a new measurement, a candidate-LBA guarantee, or an external wall-clock calibration. The separate full-layer interval reconstruction preserves an unmatched leading completion and is not a short-read service curve.
- **EMU / SIM / new PHYS:** none was run or produced by this task. Four N64 ROM images were HOST-built only; their manifest marks physical admission and calibration eligibility false. Upload readback, execution, correctness on console, and throughput remain unproved.

The kill criterion found no wrong packed row in the tested bytes. Consumer misses do reject “fully hidden I/O” for the affected finite policies. The replay does not price the actual candidate consumer deadline, actual card image, CPU command overhead, whole-model allocation lifetime, or all cache states. It does not show model quality, clean data, a complete RDRAM fit, or candidate speed.

## Reproduction and artifacts

Run from `/Volumes/NVM/Paperclip/workspaces/tensor64/novel_n3_engram_trace/`:

```sh
python3 replay.py generate --canonical inputs --out generated
cc -std=c11 -O2 -Wall -Wextra -Werror packet_verify.c -o packet_verify
python3 -m unittest -v test_replay.py
./packet_verify generated/naive34.packet generated/naive34.sectors
./packet_verify generated/packed15.packet generated/packed15.sectors
python3 service_replay.py
python3 -m unittest -v test_playback.py
PYTHONDONTWRITEBYTECODE=1 ../.sco140-venv/bin/python verify_torch_indices.py
python3 make_artifact_manifest.py
python3 make_review_bundle.py
```

Saved HOST results: 16 replay unit tests passed; one playback-stub test passed with AddressSanitizer (ASan) and UndefinedBehaviorSanitizer (UBSan); both packet validators accepted; CPU-only index parity had 40,960 comparisons and zero errors. Playback stubs do not emulate N64, SC64 or SD timing.

Key files:

- `replay.py`, `generated/{naive34,packed15}.trace.jsonl`, `generated/events/*.jsonl.gz`, and `generated/demand_results.json`: deterministic address/deadline traces and 480 bounded-buffer scenarios.
- `generated/validation.json`, `packet_verify.c`, and `generated/*.packet` / `generated/*.sectors`: row identity, packing, guard and packet validation.
- `generated/service_samples.json`, `generated/service_replay_results.json`, `generated/long_domain_intervals.json`, and `generated/tail_domain_metadata.json`: separated historical service domains and the limits of their reuse.
- `generated/source_manifest.json`, `generated/artifact_manifest.json`, and `generated/rom_manifest.json`: source, output, toolchain, ELF and ROM pins. `make_artifact_manifest.py` hashes every workspace file except its own output, the temporary `packet_verify` executable, Python bytecode caches, Paperclip helper receipts, and ZIP delivery archives.
- `rom_build/*/*.z64`: four HOST-built candidate-shaped diagnostic ROMs, 360,448 bytes each; none was uploaded or executed.
- `n3_review_bundle.zip`: compact issue attachment for the Lead. It contains the address/deadline traces, summary replays, validators, source/ROM manifests and four HOST-built ROMs, while omitting source snapshots and per-scenario event shards; those remain pinned in the assigned workspace. No private raw capture is included.
- `LEAD_RECIPE.md`: nonexecuted follow-up procedure. Provisioning its synthetic sector data would be an SD write and needs separate owner authorization and current exclusive device ownership under the shared procedure.

The source snapshot is bound to canonical HEAD `e35906d7019c9006471b4a20e1eadc91625d4c06`; referenced input bytes and outputs have separate hashes in the manifests. The implementation and generated evidence are in commit `8a36f5a06678645637969ac0b3d5201353e08b0a`; this report is a follow-up handoff.

## UNCLEAN residuals and next step

Residuals: public synthetic token IDs and synthetic row values; no checkpoint; actual candidate consumer timing and allocation lifetimes unknown; historical service comes from one card/session and does not calibrate another card or candidate LBA; no complete-model fit, trained arithmetic, quality result, emulator execution, or new physical run.

Next, the Lead reviews the source and ROM pins, identifies an authorized fixture medium and permitted range, and completes the required emulator/control-flow admission. If those conditions are satisfied, use the exact nonexecuted recipe for one serial packed15 correctness smoke with ROM readback and private raw capture; stop on any mismatch. Only a correct baseline can admit the separate short-BRAM comparison within the Lead's authorized device lane. No console, lock, SD write, reset, upload, firmware action, GPU job, or training was authorized or performed here.

## Manually loaded skills for this continuation

Read `/Volumes/NVM/n64-research/skills/MANUAL_LOADING.md` and the required corpus entry points: `AGENTS.md`, `README.md`, `n64-reference/RESEARCH_MAP.md`, `INDEX.md`, `COVERAGE.md`, `UNANSWERED_QUESTIONS.md`, `skills/ramp-up/README.md`, the shared evidence contract and the skills router.

Manually loaded: `n64-corpus-navigation`, `n64-platform-overview`, `n64-reference-research`, `n64-reference`, `n64-corpus-retrieval`, `tensor64-codesign`, `n64-pi-dma-analysis`, `n64-rdram-and-ri`, `n64-rdram-floorplan-codesign`, `n64-cache-and-dma-coherency`, `n64-vr4300-cache-management`, `n64-rsp-and-sp-dma`, `n64-cartridge-streaming-engram`, `n64-summercart64`, `tensor64-evidence`, `tensor64-sc64-loop`, `n64-physical-measurement`, `n64-benchmark-rom`, `tensor64-branch-workflow`, `z-agent-tensor64-hil` (read through the authorized Paperclip skill-file API), and the Paperclip workflow skill. Selected files were readable after correcting one mistyped floorplan-skill path; the failed attempted path was `/Volumes/NVM/Paperclip/instances/main/skills/55cef09f-ec08-4e71-8e7f-2afb4a912ce8/import-staging-n64-rdram-floorplan-codesign-9bfe584f0031/SKILL.md` (`No such file or directory`). The catalog path with `import-staging-sco125-n64-rdram-floorplan-codesign-9bfe584f0031` was readable.

Intentionally skipped: `n64-rsp-ternary-simd`, `n64-test-rom-source-analysis`, `tensor64-build-ares`, and the remaining catalog modules that do not cover this host replay, ROM handoff review or physical-run planning. No hardware authority comes from loading a skill.
