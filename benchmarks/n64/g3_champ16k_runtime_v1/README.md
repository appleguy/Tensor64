# G3 input and head boundary — incomplete runtime

This is a synthetic, UNCLEAN asset-and-arithmetic increment for T-70. It does
not build a ROM and does not bind either helper into `e_step`. Nothing here
proves guest memory fit, SD behavior, or N64 timing.

The adapter converts the pinned 16K resident embedding tiles into independent
272-byte rows: 256 bytes of low-nibble-first i4 followed by eight big-endian Q15
scales. A row contains the same codes and scales as the original tile; eight
rows share each original scale but each emitted row has its own copy. Generate
rank-128 A (128x512) and B (16384x128) with the existing synthetic `rand_mat`
and pinned tile format; neither factor is derived from a dense head. The
manifest binds the resident, source files, seed, and all output hashes.

`input_row.h` decodes one already-loaded row. `rank_head.h` composes the
backend's GEMV, existing activation quantizer, and second GEMV, preserving Q6
rounding and first-index tie behavior. The caller must supply aligned buffers,
the backend, and the final-normalized quantized input. `host_asset_check.c`
compares every row and scale to the pinned SOL5 kernel, verifies all A and B
Q6 outputs against independent scalar arithmetic, and checks composed head
outputs. It does not run the full decoder or establish guest correctness.

Reproduce with the pinned failed diagnostic's resident as input; the adapter
creates a new directory exclusively under the private runtime-binding root:

```sh
python3 scripts/build_g3_champ16k_runtime_v1.py --resident /Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/build_g3_champ16k_ctx128_v1/g5l2/build/obj/fsroot/x5_resident.bin --output /Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/runtime_binding/assets_v2
```

The host checker uses Apple Clang `-mcpu=native` on the M2 Ultra, the pinned
SOL5 kernels, and F704/G5/R2/E10/F640/A2/16K defines. Its exact invocation was:

```sh
bash benchmarks/n64/g3_champ16k_runtime_v1/run_host_check.sh /Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/build_g3_champ16k_ctx128_v1/g5l2/source /Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/build_g3_champ16k_ctx128_v1/g5l2/build/obj/fsroot/x5_resident.bin /Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/runtime_binding/assets_v2
```

The result is retained as `assets_v2/host_check.txt`.

Remaining: stage a row through DFS/PI with correct cache and 64 KiB boundary
handling and coordination with the x5v6 PI/SD scheduler; retire the dense
resident table; bind A/B and this head into the guest and a full CPU oracle;
emit allocation/free telemetry and actual pointer-derived sizes; resolve and
check I-cache placement; build both contexts and run sequential ares smokes.
Do not assume a direct DFS read is safe during the existing SD/PI chain.
