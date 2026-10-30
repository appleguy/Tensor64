# SCO-80 / SCO-127 synthetic token resource-envelope pilot

A bounded physical pipeline, not a trained LM or a new orchestration layer. It reuses the corrected production INT4/Q6 RSP kernel, canonical SC64 session/UUID capture/readback/park helpers and the existing F2/F3 architecture manifests. No GPU work, paid inference or cloud service.

## Work frozen before acquisition

F2: 20 logical layers, 15 recurrent updates and five attention contexts; 41,353,216 manifest matrix MACs represented by 2,524 32x512 RSP tiles; 14,489,296 requested cartridge bytes represented by 1,769 8-KiB PI transfers (14,491,648 actual bytes). F3: 16 layers, 12 recurrent plus four attention contexts and a real four-expert 384-input CPU router; 29,212,672 MACs represented by 1,783 tiles; 12,767,952 requested bytes represented by 1,559 transfers (12,771,328 actual bytes).

The 384-wide CPU state is updated causally from each layer's verified RSP output digest. The real INT8 K/V arrays have 256 positions, 64 dimensions, and five layers (163,840 bytes allocated); all 256 positions are scanned for six queries per attention layer, with one slot updated. Linear positive integer attention weights deliberately replace softmax. A 2,457,600-byte pinned weight arena is placed at RDRAM physical 4 MiB, clear of the low-code/stack/heap region. It supplies the compute tiles beyond streamed tiles. Resident and streamed banks use sixteen distinct verified fixture banks.

Run three repetitions of CPU-only, serial PI+RSP, two-buffer overlapping PI+RSP, and PI+CPU for both families. Alternate family/mode order each repetition. Per-token Count starts after state preparation and ends after the last CPU recurrent/attention update; capture start/end/delta, CPU router and state cost, PI wait (not the actual concurrent DMA-service interval), RSP/SP observation spans, exact transfer/tile counts, state and route hashes. The CPU-only and PI-only controls inject the same precomputed exact tile-oracle hashes; only serial/overlap execute the RSP tile workload. Each compute tile checks the full 32-row output hash against the independently computed, already pinned int64 oracle. Final CPU state and route hashes match the compiled portable host reference. Do not sum overlapping component durations.

## Falsifiable decision

At the same matched fixture and work budget, does overlapping PI with RSP lower end-to-end synthetic-pass latency relative to serial execution, and does F3 retain its PI-floor advantage once actual CPU routing, 256-hot-KV and scheduling overhead are present? Report all three raw repetitions, nominal Count-frequency conversions, spreads, and reversals. The nominal 46.875 MHz clock is not an external calibration. No performance acceptance threshold is invented after capture.

This can reject a synthetic schedule's sub-second feasibility. It cannot prove useful coherent language generation, trained quality, actual expert locality, mixed-precision format cost, or the full candidate dependency DAG. Matrix work is rounded up to the existing 32x512 kernel and distributed across layers. The sixteen fixture banks repeat; total service bytes and MAC budget match, but total unique model capacity does not. Shared-layer latency observations are not substituted for a trained F2/F3 quality study. Source manifests are 512-context; this explicit pilot uses 256 hot positions.

## Acquisition and restoration

Build output and raw captures are create-only private paths under Tensor64-Private/working/physical-sc64/synthetic-token. Before a physical run, validate the committed source inventory, ROM/ELF identity, source manifest hashes, 8-MiB/stack/heap/pinned-arena bounds, host oracle and park ROM pin. The supported runner composes existing `sc64_session`, `_recorded_rowpair_session`, `RawCapture`, passive debug and readback helpers. During each Count interval there is no host probing. The guest enables only the already-used fast PI tuple 5/4/15/0 and restores the captured 64/18/7/3 before DONE. Stop on missing START, numerical/state/canary error, timeout or restoration failure. Park ROM is uploaded and read back under the same lock. Preserve any failed run without retrying unchanged. The one mutable ROM region is the existing generation mailbox at 0x200000..0x200200; every other ROM byte must match after the run.

## Commands

`python3 build.py --output <new-private-build>` creates HOST artifacts. `python3 run_physical.py --build <build> --output <new-private-capture> --offline-preflight` stops before hardware. Remove only `--offline-preflight` for the operator-authorized acquisition when the SC64 lock is available. `python3 verify.py --build <build> --capture <capture> --output <new-summary>` is entirely offline. Run `python3 -m unittest discover -s benchmarks/n64/synthetic_token_pipeline_v1 -p test_contract.py -v` from the repo for focused checks.

Original owners remain SCO-80 Tensor64 Lead and SCO-127; current operator continues during the Lead's provider quota hold. There is no separate synthetic pipeline agent or mandatory review ceremony.
