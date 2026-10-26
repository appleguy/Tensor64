# X5 v6 FFN inter-array data-pad builder proof

Host-only validation for the dense X5 v6 data-layout probe used by the predictor-fitter lane. Source commit: `d1e4046da7a2fb208ac0eefe5e26582e06fe5e00`. The flag `--ffn-data-pad N` inserts N zero bytes before WU (up projection) and before WD (down FFN projection) in each dense layer record. N is a multiple of 64 in 0..65536. Each pad is included in the layer/core file length and in the PI asset byte count. The guest mapper skips both ranges and advances the CPU metadata offset accordingly. The flag rejects MoE and `--wcheck`; default N=0 preserves the existing group-blob bytes.

## Test

```
PYTHONDONTWRITEBYTECODE=1 /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m pytest -q \
  --basetemp=/Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/predictor-fitter/pytest-builder-pad-final2 \
  experiments/t64_quality/test_heldout_x5_v6.py -k ffn_data_pad
```

Final result: **2 passed, 34 deselected**. The byte-layout test checks the unpadded builder blob against the existing base builder, then parses both records in an F1024 group blob. It verifies the exact WU/WD zero pads, every code/scale payload offset and byte sequence, the shifted norms/step embeddings, and the record/file size changes. The compiled build below generated the complete G5/R2 core assets. An earlier run failed because the new test advanced past only one of two step embeddings; the assertion loop was corrected, and the final run passed.

## Compiled build

Command (no emulator or physical-console run):

```
PYTHONDONTWRITEBYTECODE=1 nice -n 10 /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 \
  scripts/build_heldout_x5_v6.py --builds g5l2 --engram real --pi-fast --text-pad 8192 \
  --ffn 1024 --ffn-data-pad 64 \
  --output-root /Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/predictor-fitter/ffn-pad-f1024-p64-build1
```

Build succeeded, including native MIPS compilation, ROM creation, I-cache alias/hot-set checks, and manifest creation. It did not upload or run the ROM.

| Artifact | Result |
|---|---|
| Build manifest | `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/predictor-fitter/ffn-pad-f1024-p64-build1/g5l2/manifest.json`; SHA-256 `e77089fd91909a9fed80d29191a6f979189bd66deeafae86dacb0f0d34321990` |
| ROM | SHA-256 `ca71c86f22325f7d453d100175de2b08b0562e98be579b30fa0f9f6bb4578010`; 14,090,240 B; build ID `t64rom1:x5v6g5l2realf1024a900b23802029129c5` |
| `x5v6_core_0.bin` | 2,262,336 B; SHA-256 `7ab7294c7eea8650fda69f871b1c506c3b53ce2b06577a1ee2bad3d02a028f31` (matches `asset:x5v6_core_0.bin` in the manifest) |
| Builder RDRAM estimate | 6,712,224 B, ANALYTIC estimate only; not a physical high-water |

The manifest records offsets relative to the layer record. At F1024 with 64 B per boundary: `WG` codes/scales are at 330,240 / 592,384; `WU` at 594,496 / 856,640; `WD` at 858,752 / 1,120,896; CPU metadata starts at 1,122,944. Thus the pad ranges are `[594,432, 594,496)` and `[858,688, 858,752)`. The first record begins at byte 64 in `x5v6_core_0.bin`; independent `od` inspection at absolute file offsets 594,496 and 858,752 found 64 zero bytes at each range. This confirms the compiled build's asset matches the registered per-record layout and that the two pad ranges do not overwrite WG/WU/WD payloads.

This proves builder and guest-reader layout agreement for a host-generated F1024 pad-64 ROM. It says nothing about physical cache timing or whether changing array placement improves CPU stage time. The larger cartridge asset/DMA footprint is part of any later pad-probe prediction and must be accounted separately from the cache hypothesis.
