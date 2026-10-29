# RDRAM boundary matrix: two failed physical attempts (state-compare stop), 2026-10-29

**Classification: PHYS diagnostic / failed. No benchmark data accepted.** Both runs executed the pinned 1,089-case boundary ROM under the shared SC64 lock, then stopped by design at the first readable-state mismatch. They are preserved as informative failures, not a bound on any RDRAM behavior.

## Provenance (identical for both)
- ROM: `t64_rdram_geometry.z64`, SHA-256 `02f131296fd7ec2c11bbee1188a3c43765383387a268d38cd648c550cc55a2c9`, build `70a47c9fb-d90454104e3b-boundary`, candidate source commit `70a47c9fb77b7d56079e4ce630475bf56272449b`, runner repo commit `f274bffdbda73717f5bdaeb37a80793a6486d67d`.
- Console: SC64 identified as SCv2, 8 MiB Expansion Pak, VI off, boot PI timing unchanged; no RDRAM/RI/PI timing field was written by the guest. Launched by Tensor64 Lead under the owner's SCO-80 direction (2026-10-29 03:41Z "Run on console anyway and keep iterating").
- Teardown on both: `sc64_session` parked the console on the idle ROM `019da4e5`. Runner stdout: `/Volumes/NVM/Paperclip/ops/sco80-runs/boundary-v1*.runner.out`.

## Results
| Run | Capture dir (private, `captures/`) | Capture SHA-256 | Failed after | Words that differed from the boot snapshot |
|---|---|---|---|---|
| 1 | `20261029-boundary-v1` | `2f041c92...5c52` | case index 3 `boundary_sw_4K_bank1m_d1_+0` (cases 0-2 passed) | state words 13 and 19: RDRAM chips at ids 4 and 6 (Expansion Pak), MODE register read `1600c080` -> `1600c0c0` (bit `0x40`, both chips) |
| 2 (replication) | `20261029-boundary-v1-rep1` | `aee3d8cd...d1a1` | case index 0 `boundary_sw_16K_edge2k_d3_+16` | state word 27: `RI_REFRESH` `007e3634` -> `007f3634` (bit 16); Pak MODE words unchanged |

Both: `DONE,status=failed,cases=0`, strict verification not passed. The second run's boot `RI_REFRESH` (`007e3634`) also differs from run 1's boot value (`007f3634`).

## Interpretation (HYPOTHESIS, not established)
- The failures are not reproducible as the same event: different case, different word. That points at the state-compare whitelist ("readable/static") containing at least one dynamic or status bit (`RI_REFRESH` bit 16; Pak `MODE` bit 6 are the candidates), not at the store kernel corrupting RDRAM registers. A real write-induced change cannot be excluded: run 1's change appeared during an uncached 4 KiB store at 0x300000.
- Do not mask these words yet. The owner's stop conditions treat unexplained register changes as stops; the response is to explain them.

## Next (planned, not run)
1. Host-build a read-only state-stability mode: no cases, N repeated snapshots of the same 35 words over about a second and across a few power-stable boots, logging per-word distinct values and times, so dynamic bits are identified without any store traffic.
2. If bits are shown dynamic, amend the compare to a documented mask with the stability capture as evidence; if `MODE`/`REFRESH` change only after stores, treat as a hardware finding and bisect the cases (stores per selector) before continuing.
3. Only then rerun the 1,089-case matrix. Do not replay the known-failing Pak `1/1/1/1` or all-zero timing values.
