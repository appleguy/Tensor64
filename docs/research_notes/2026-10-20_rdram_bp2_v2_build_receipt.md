# RDRAM B-P2 v2 build receipt

**Build:** `c90e344c9-a63ef66af22b` (clean source tree), built 2026-10-20.  
**Evidence class:** host build and synthetic host verification only. No console, cart, USB, serial, SD, or physical capture operation was performed.

## ROM

- ROM: `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_bp2_v2/t64_rdram_geometry.z64`
- Size: 540,672 bytes
- SHA-256, independently checked with `zhash`: `a78a1be0faaea13705c0983ea5412adf6b4e7350a0317c66477fd1a4297203bd`
- ELF SHA-256: `a6ebfeeef601920624b17d96f9b267c0664941d2b0b7b26f375637b69d374615`
- Case count: **152** (141 shuffled, then 11 VI-blank phase cases)
- Toolchain: `mips64-elf-gcc (GCC) 16.2.0`
- Source commit: `c90e344c9b8df1c4067bfe7b7f7d6ee5c0e54a0d`
- Case-list SHA-256: `2332714d5aa3eacfc185b9ae833d56cc84dfbb68834e91391649a03ac8ece140`

The ROM and ELF, full build log, build receipt, and case list are in the private build directory above; they are not committed to Git.

## Case-list delta from B-P2 v1

The v1 list has 138 cases. All 138 names and parameters are unchanged in v2. Three new cases join the shuffled portion:

- `unc_seq_w0_b1`: uncached word walk starting at `0x180000`.
- `unc_pair_x_d2d3_b0`: pair addresses `0x480000` / `0x680000`.
- `unc_pair_x_d2d3_b1`: pair addresses `0x500000` / `0x700000`.

Eleven VI-blank phase entries follow the shuffled cases: `_viblank` copies of `unc_seq_w0`, `unc_seq_w0_b1`, `unc_seq_w1`, `unc_pair_s1M_d0`, `unc_pair_s512K_d0`, `cached_fill_64k_0`, `cached_fill_64k_1`, `spdma_1k_d0`, and `spdma_1k_d1`, plus `ovh_walk_lw_viblank` and `ovh_pair_viblank`. The measured-case overhead references point to those VI-blank baselines.

## Host verification

`python3 benchmarks/n64/rdram_geometry_probe/test_verify_capture.py` passes all 8 tests using `fixtures/synthetic_bp2_v2_log.txt`. The verifier also rejects the saved v1 B-P2 capture at the intended strict-header check: it does not begin with `T64RDGEO,START`. That capture remains incomplete evidence and was not modified.

## Operator HIL command

This uses the v2 ROM and preserves the s1 runner flags. Run only under the SC64 session lock and write into a new capture directory:

```sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64"
W=/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1
python3 scripts/run_rdram_probe_physical.py --rom "$W/build_bp2_v2/t64_rdram_geometry.z64" \
  --expect-sha a78a1be0faaea13705c0983ea5412adf6b4e7350a0317c66477fd1a4297203bd \
  --done-prefix 'T64RDGEO,DONE' --output "$W/captures/20261020-bp2-v2" \
  --wait-lock 300 --session-limit 600
python3 benchmarks/n64/rdram_geometry_probe/verify_capture.py \
  --log "$W/captures/20261020-bp2-v2/usb_log.txt" \
  --receipt "$W/build_bp2_v2/build_receipt.json" \
  -o "$W/captures/20261020-bp2-v2/summary.json"
```

## Deviations and limits

- No HIL run was performed; the console remains with its operator. The VI-blank effect, slice map, and alias behavior have not yet been physically observed with this v2 ROM.
- The builder reports `dirty: false`; source/build provenance is in `build_bp2_v2/build_receipt.json`.
- The build produces a v2 ROM from the existing B-P2 source tree; no prediction or physical-performance conclusion is included here.
