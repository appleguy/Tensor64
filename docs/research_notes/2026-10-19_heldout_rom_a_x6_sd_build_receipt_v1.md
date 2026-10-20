# Held-out ROM A X6 + SD build receipt

## Status and scope

Built two native ROMs because `E_F_CFG` is a compile-time shape. This work was
build and host verification only. No console, SummerCart64, USB, serial port,
or SD card was accessed. The physical runner is ready for the owner to execute
under one SC64 lock session, with the control ROM followed by X6 for three
interleaved repetitions.

The resident baseline is the SOL5 `video_cached_wait_build1` configuration,
using the committed SOL4 core from source commit
`8e7337057853f83fef50a248f608a7dc95309652` and the cached-wait RSP GEMV
overlay. The baseline's 439.815 ms/token is measured physical evidence from
the October 15 capture; none of the timings below are physical measurements.

## Cases and protocol

All packs use deterministic synthetic Gaussian INT4 weights with per-tile
scales, `T64E2E01` v1 and 50 tensors, seed `20261019`. The prompts contain 128
fixed token IDs; each run performs a 128-token context and one generated token.
The host oracle is compiled from the same core source and numerical contract
as each ROM.

| Case | ROM | Execution |
|---|---|---|
| `ctrl_f1024` | control | SOL5 resident default path, FFN 1024. No per-token cartridge PI weight transfer. Host oracle token 2012, logit CRC32 `16cf5e8b`. |
| `engram_sd` | control | Same FFN 1024 v1 pack. Engram compute is absent. Eight random, read-only 512-byte SD reads happen at decode-token start; data is checksummed and does not feed the oracle-checked vector. Host oracle token 2012, logit CRC32 `16cf5e8b`. |
| `x6_f1344` | X6 | Resident FFN 1344 (`21 × 64`), other geometry unchanged. The down projection's 1344 activation columns exceed the 512-column cached-ACT limit and use streamed-ACT. Host oracle token 3385, logit CRC32 `6a1dd243`. |

The source logs the per-decode overlay counts: 55 cached-ACT and 12 streamed-ACT GEMVs, with streamed columns equal to the compiled FFN width. The runner rejects any other counts, SD read count, checksum format, prompt timing, or RDRAM high-water.

## ROM and memory layout

SummerCart64 `cart_size` is `0x03FE0000` bytes. Each ROM image begins at
`0x10000000`; the whole image range includes code, data, weights, and prompts.
There are no extra banks, cores, or experts. The save area is the separate
SC64 SRAM mapping and is outside the ROM/cart-SDRAM image.

| ROM | Bytes | Image range | Prompt offset / bytes | Weights offset / bytes | ROM SHA-256 |
|---|---:|---|---|---|---|
| `control/e2e_decoder_v1.z64` | 5,849,088 | `[0x10000000, 0x10594000)` | 279,984 / 536 | 281,008 / 5,554,688 | `26c2c3f67e730daf9e97631baf71adfc451f4e99994ef7a58722104352e23b5c` |
| `x6/e2e_decoder_v1.z64` | 6,569,984 | `[0x10000000, 0x10644000)` | 260,688 / 276 | 261,456 / 6,297,728 | `41a13bbae59686d1a9b8c4c397cb806a7b04d29ec43f2702cee84fb6051e43a4` |

Both images are below `0x03FE0000`. The control RDRAM high-water projection is
6,498,880 B. X6 is projected at 7,245,908 B, 351,572 B below the 7,597,480 B
safety limit. These are analytic projections from the measured 6,498,368 B
baseline plus the X6 weight/state deltas; they are not physical RDRAM results.
The ROM reports actual high-water at runtime and fails if it exceeds the limit.

Each ROM applies and reads back DOM1 LAT/PWD/PGS/RLS as `5/5/15/1` after DFS,
asset loading, and correctness canaries; it logs the profile once and restores
the previous values before idle. PI weight bytes/token are zero for the
resident path; PI MB/s is `NA` when no PI weight transfer is measured. SD
bytes, read count, and read ticks are logged separately.

## Plan and validation

`codesign/tools/heldout_rom_a_x6_sd_plan_v1.json` contains one candidate per
case and was evaluated by `capacity_candidates_v1.py`; the candidate loader
and evaluator produced three rows. For `engram_sd`, the plan keeps
`engram_v2: null`, eight random reads, 4,096 B/token, and
`engram_compute: absent`. The simulator adds its 7.112 ms/token SD random-read
primitive, but because no Engram configuration exists, it reports no SD
Engram-bus occupancy or Engram compute. This is a plan-expressibility gap for
the standalone SD-read probe and is explicitly not claimed as a prediction of
the ROM's physical timing.

The normal CLI reached the candidate evaluation but stopped at the unrelated
trainer expressibility smoke because PyTorch is not installed in this host
Python. The plan evaluation was rerun through the same tool module with only
that optional smoke replaced by a `skipped` record; output is in
`/Volumes/NVM/Tensor64-Private/working/heldout_rom_a_x6_sd_v1/plan_check_bypass_20261019/`.

Checks completed:

- `python3 -m py_compile scripts/build_heldout_rom_a_x6_sd_v1.py scripts/run_heldout_rom_a_x6_sd_v1_physical.py scripts/test_heldout_rom_a_x6_sd_v1.py` — passed.
- `python3 -m unittest scripts.test_heldout_rom_a_x6_sd_v1 -v` — 5 tests passed. Covers case/prompt generation, family-builder input pinning, valid control/SD and X6 telemetry, and rejection of wrong GEMV width or SD read count.
- `scripts/run_heldout_rom_a_x6_sd_v1_physical.py::validate_build` — accepted both built manifests, ROM/header/build identities, oracle lengths, cart layout, and HWM projection.
- The builder ran the host oracle for both control prompts and the X6 prompt. No physical capture or strict SRAM verification was performed because HIL is reserved to the owner.

## Artifacts and command for owner HIL

Build directory:

`/Volumes/NVM/Tensor64-Private/working/heldout_rom_a_x6_sd_v1/builds/20261019_heldout_retry3`

Exact HIL command (the runner uploads and captures control then X6 ×3 inside
one `sc64_session`, has a 1,200-second session limit, raises on `GuestCrash`,
and invokes the strict SOL5 verifier):

```sh
python3 scripts/run_heldout_rom_a_x6_sd_v1_physical.py \
  --build-root /Volumes/NVM/Tensor64-Private/working/heldout_rom_a_x6_sd_v1/builds/20261019_heldout_retry3 \
  --output /Volumes/NVM/Tensor64-Private/working/heldout_rom_a_x6_sd_v1/captures/20261019_heldout \
  --wait-lock 300
```

## Known deviations from a trained architecture

- Weights are deterministic random INT4 packs, not L30 checkpoint weights and
  not a quality evaluation.
- This SOL5 core has no Engram v2 lookup path. `engram_sd` measures only the
  requested eight SD reads; their bytes never enter the decoder output.
- The 1344-wide X6 case is a synthetic shape extension, not a trained model.
- Only one generated token is requested after the 128-token prompt.
- The two shapes use separate ROMs, run back-to-back in one future lock
  session, because the FFN width is compile-time.

## Provenance

- Measured resident baseline: `docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md` and
  `/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol5_pipeline_20261015/video_cached_wait_build1/manifest.json`.
- Cached/streamed-ACT overlay: `benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S`.
- Read-only SD range and geometry guard source: `benchmarks/n64/sd_tail_probe/main.c` and `benchmarks/n64/sd_probe_geometry.h` (`LBA 8192..524288`).
- Builder source ref: `8e7337057853f83fef50a248f608a7dc95309652`; implementation build commit: `ac28486837e2a99c2e0ebc94ec446c441c77f0ae`.
- Simulator output is labeled by `capacity_candidates_v1.py` as SOL5-calibrated prediction; RDRAM values here are analytic; host oracle CRCs are software results; no held-out physical timing is yet available.
