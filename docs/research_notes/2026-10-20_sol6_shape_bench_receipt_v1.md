# SOL5 vs SOL6 per-shape GEMV bench receipt

Host-only build work; no SC64 lock, console operation, or physical timing occurred. Physical execution is pending the Co-design Lead.

## Artifacts

- ROMs/manifests: `/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/shape_bench/sol5_v3/` and `sol6_v2/` (create-only v1 outputs from the initial build are retained; v2 are the reviewed builds).
- SOL5 ROM SHA-256: `0afc710b5ea050bbe0c3324344f4d2951181c842939ba88a73b89560ec4b9d93`.
- SOL6 ROM SHA-256: `5c0c5f8fee87a446534635d2b0b28eb42209ac7d1d72be73eabe75bcb6341001`.
- `zhash` produced the same digests. Both builds use the same fixed shape-seeded synthetic data generator.
- Builder: `scripts/build_sol6_shape_bench.py`; physical capture reuses `scripts/run_rdram_probe_physical.py`; parser: `scripts/summarize_sol6_shape_bench.py`.

## Host checks

- ROM builds completed with the native N64 toolchain for SOL5 and SOL6.
- `pytest -q tests/test_summarize_sol6_shape_bench.py`: 2 passed.
- `cc -std=c11 -Wall -Wextra -Werror` host fixture checked SOL6 repack/DMEM scale ordering against the canonical getter for all six shapes: passed. Fixture source and stub header were in task temp storage.
- Ares functional run skipped: existing `benchmarks/n64/tools/run_ares_mac.sh` hardcodes `/tmp/ares_runs`, contrary to owner temp-file policy O-055.

## Physical capture commands

Run these ten commands in order for five alternating SOL5/SOL6 sessions. Replace each `RUN_XX` with a new output directory. Each runner session is capped at 120 seconds and uses `T64SHAPE,DONE` as its terminal marker.

```sh
python3 scripts/run_rdram_probe_physical.py --rom /Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/shape_bench/sol5_v3/sol6_shape_bench.z64 --expect-sha 0afc710b5ea050bbe0c3324344f4d2951181c842939ba88a73b89560ec4b9d93 --done-prefix 'T64SHAPE,DONE' --output RUN_01 --session-limit 120
python3 scripts/run_rdram_probe_physical.py --rom /Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/shape_bench/sol6_v3/sol6_shape_bench.z64 --expect-sha 5c0c5f8fee87a446534635d2b0b28eb42209ac7d1d72be73eabe75bcb6341001 --done-prefix 'T64SHAPE,DONE' --output RUN_02 --session-limit 120
python3 scripts/run_rdram_probe_physical.py --rom /Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/shape_bench/sol5_v3/sol6_shape_bench.z64 --expect-sha 0afc710b5ea050bbe0c3324344f4d2951181c842939ba88a73b89560ec4b9d93 --done-prefix 'T64SHAPE,DONE' --output RUN_03 --session-limit 120
python3 scripts/run_rdram_probe_physical.py --rom /Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/shape_bench/sol6_v3/sol6_shape_bench.z64 --expect-sha 5c0c5f8fee87a446534635d2b0b28eb42209ac7d1d72be73eabe75bcb6341001 --done-prefix 'T64SHAPE,DONE' --output RUN_04 --session-limit 120
python3 scripts/run_rdram_probe_physical.py --rom /Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/shape_bench/sol5_v3/sol6_shape_bench.z64 --expect-sha 0afc710b5ea050bbe0c3324344f4d2951181c842939ba88a73b89560ec4b9d93 --done-prefix 'T64SHAPE,DONE' --output RUN_05 --session-limit 120
python3 scripts/run_rdram_probe_physical.py --rom /Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/shape_bench/sol6_v3/sol6_shape_bench.z64 --expect-sha 5c0c5f8fee87a446534635d2b0b28eb42209ac7d1d72be73eabe75bcb6341001 --done-prefix 'T64SHAPE,DONE' --output RUN_06 --session-limit 120
python3 scripts/run_rdram_probe_physical.py --rom /Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/shape_bench/sol5_v3/sol6_shape_bench.z64 --expect-sha 0afc710b5ea050bbe0c3324344f4d2951181c842939ba88a73b89560ec4b9d93 --done-prefix 'T64SHAPE,DONE' --output RUN_07 --session-limit 120
python3 scripts/run_rdram_probe_physical.py --rom /Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/shape_bench/sol6_v3/sol6_shape_bench.z64 --expect-sha 5c0c5f8fee87a446534635d2b0b28eb42209ac7d1d72be73eabe75bcb6341001 --done-prefix 'T64SHAPE,DONE' --output RUN_08 --session-limit 120
python3 scripts/run_rdram_probe_physical.py --rom /Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/shape_bench/sol5_v3/sol6_shape_bench.z64 --expect-sha 0afc710b5ea050bbe0c3324344f4d2951181c842939ba88a73b89560ec4b9d93 --done-prefix 'T64SHAPE,DONE' --output RUN_09 --session-limit 120
python3 scripts/run_rdram_probe_physical.py --rom /Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/shape_bench/sol6_v3/sol6_shape_bench.z64 --expect-sha 5c0c5f8fee87a446534635d2b0b28eb42209ac7d1d72be73eabe75bcb6341001 --done-prefix 'T64SHAPE,DONE' --output RUN_10 --session-limit 120
python3 scripts/summarize_sol6_shape_bench.py RUN_01 RUN_02 RUN_03 RUN_04 RUN_05 RUN_06 RUN_07 RUN_08 RUN_09 RUN_10
```
