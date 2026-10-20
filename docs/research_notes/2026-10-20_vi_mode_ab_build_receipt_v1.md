# Decoder VI-mode A/B build receipt — 2026-10-20

Status: **BUILD-ONLY COMPLETE.** Four decoder ROMs share one linked ELF; the 32-bit mode word at ROM offset `0x2b05c` selects the mode. No SC64 lock, deployer, console, or physical measurement was used.

## Artifacts

Private outputs are under `/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v1/`:

- `base/`: single compiled ELF, unpatched mode-0 ROM, manifest, exact expected oracle, prompts, and host-reference files.
- `vi_mode_0/` through `vi_mode_3/`: each contains its patched ROM, byte-identical ELF, `expected.json`, prompt files, and runner-compatible manifest.
- `icache_audit.txt` and `baseline_icache_audit.txt`: current VI A/B ELF and the earlier `full_decoder_sol5_retry2` comparison.

The base build reused the existing SOL5 oracle; `expected.json` SHA-256 is `d3d52fa409aa4a5458c5e840035591005a85433ccb85a5383d5d44432ce12407`. The common ELF SHA-256 is `24d82e618366642c493f86463919d28b55e91f2460289da46935fa97d3f9fa26`.

| Mode | ROM SHA-256 | Patched word (big-endian) |
|---|---|---|
| 0 — inherit | `697e4a42acf67ad0eec0e529e96c01c25152b8ccbac130c932dfbbd2f58f545c` | `00000000` |
| 1 — VI off | `ca017e0ab1e7a69e7ebdfce3b04cf0b375650a905a9e2c9cb011c66201636c98` | `00000001` |
| 2 — 320×240 16 bpp NTSC | `159cac33a1717e07fb2da0d220bec686bfac0b1f2fe8dc30fb303229d264690f` | `00000002` |
| 3 — 640×480 32 bpp NTSC interlaced | `70c1bb461973150c9bd56ce405717d86da7a5e8e90450c9c010f615ea4e54c2f` | `00000003` |

The mode word is the only ROM byte range changed; mode 0 is byte-identical to the base ROM. The patcher verified each manifest digest and verified the same ELF digest for all four directories. The new build checks the weight region size before modes 2/3: mode 3 requires 1,228,800 contiguous bytes; the loaded weights are 6,340,608 bytes and `memalign(64)` supplies the required 8-byte alignment. No framebuffer or display allocation is made. Mode 0 leaves VI registers untouched; mode 1 writes `VI_CTRL=0`; modes 2/3 directly program VI MMIO. Telemetry emits `T64VI,...` before decode and `T64VI_AFTER_DECODE,ctrl=...` after decode through the existing USB/SRAM logger.

## Register values and analytic scanout payload

Register addresses and definitions come from libdragon primary source snapshot `preview@39d0d6096130836a65710da6730290701d060272`, corpus source ID `libdragon`. `vi.c:29-38` defines NTSC timing and output bounds; `vi.c:877-906` establishes VI reset defaults; `display.c:252-296` selects progressive/interlace, gamma-none, and resample settings; `vi.c:388-396,435-467` defines origin, width, scale, and serrate behavior; `display.h:172,180` defines the 320×240 progressive and 640×480 half-interlace modes; and `vi.h:224-241,261-296,342-403` defines the field masks and encodings. These are source-derived register values, not physical timing evidence.

The direct-write tuple below includes writable registers 0–3 and 5–13; register 4 (`VI_CURRENT`) is read-only. `VI_ORIGIN` is the runtime physical address of the existing weights buffer. Unlisted register 4 is not written.

| Register | Mode 1 | Mode 2 | Mode 3 |
|---|---:|---:|---:|
| `VI_CTRL` | `0x00000000` | `0x00003202` | `0x00003243` |
| `VI_ORIGIN` | inherited | weights physical address | weights physical address |
| `VI_WIDTH` | inherited | `0x00000140` (320) | `0x00000280` (640) |
| `VI_V_INTR` | inherited | `0x00000002` | `0x00000002` |
| `VI_BURST` | inherited | `0x03e52239` | `0x03e52239` |
| `VI_V_TOTAL` | inherited | `0x0000020d` | `0x0000020c` |
| `VI_H_TOTAL` | inherited | `0x00000c15` | `0x00000c15` |
| `VI_H_TOTAL_LEAP` | inherited | `0x0c150c15` | `0x0c150c15` |
| `VI_H_VIDEO` | inherited | `0x006c02ec` | `0x006c02ec` |
| `VI_V_VIDEO` | inherited | `0x00230203` | `0x00230203` |
| `VI_V_BURST` | inherited | `0x000e0204` | `0x000e0204` |
| `VI_X_SCALE` | inherited | `0x00000200` | `0x00000400` |
| `VI_Y_SCALE` | inherited | `0x00000400` | `0x00000800` |

Mode 2 uses `VI_PIXEL_ADVANCE_DEFAULT | VI_AA_MODE_RESAMPLE | VI_CTRL_TYPE_16_BPP`; mode 3 adds `VI_CTRL_SERRATE` and uses `VI_CTRL_TYPE_32_BPP`. `VI_V_TOTAL` low bit follows `vi_set_interlaced`: one for progressive, zero for interlace. Scale values follow `vi_set_xscale` / `vi_set_yscale` for the NTSC 640×480 output rectangle.

Analytic nominal payload uses the source's `vi_get_refresh_rate` formula, `48,681,818 Hz` NTSC clock, and the programmed totals; it excludes filter overfetch and bus arbitration. Progressive mode 2 scans `320×240×2` bytes at 59.826 frames/s: **9,189,301 B/s**. Interlaced mode 3 scans `640×480×4` bytes at 29.970 full frames/s (59.940 fields/s): **36,827,218 B/s**. Modes 0/1 do not have a fixed scanout payload; mode 0 inherits state and mode 1 disables VI.

## Layout and I-cache audit

The audit reports a 14,240-byte hot-function footprint, 445 distinct I-cache lines (86.9% of 16 KiB), 26 pairwise conflict entries, and one caller/callee conflict (`memset` ↔ `rspq_next_buffer`, one shared line). The prior `full_decoder_sol5_retry2` ELF audit reports 14,048 bytes, 439 lines, 32 conflict entries, and one caller/callee conflict (`lrintf` ↔ `t64_kv_store`, eight shared lines). This is a changed static conflict pattern, not a measured performance result.

Compared with that earlier SOL5 build, common ELF symbols move: `.text` is 0x6a0 bytes smaller, `.data` 0x270 bytes smaller, `.bss` is unchanged; `main` moves -0x1e0, `e_step` and `t64_swiglu` -0x2e0, `rsp_gemv` -0x100, `_gp` / `__bss_start` -0xae0, and `__bss_end` -0xaf0. The comparison is not solely the VI addition: baseline manifest source hashes differ for the task-edited `main.c` plus `sol5_video.h` and `rsp_scaled_i4.S`, so the old address shift cannot be attributed just to this task. All four modes share the same new ELF and its layout.

## Build and validation commands

Build the common base and patch the four ROMs:

```sh
python3 scripts/build_sol5_pipeline_v1.py --vi-mode-word --source-ref 8e7337057853f83fef50a248f608a7dc95309652 --output '/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v1/base' --export-dir '/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L30_v1/export_v1' --prompts '/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L30_v1/prompts_v1.json' --oracle-cache '/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/full_decoder_sol5/expected.json'
python3 scripts/patch_sol5_vi_mode_variants.py --base '/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v1/base' --output-root '/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v1'
```

Physical commands for the later console slot (not run in this task):

```sh
python3 scripts/run_sol5_pipeline_v1_physical.py --build '/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v1/vi_mode_0' --output '/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v1/run_mode_0'
python3 scripts/run_sol5_pipeline_v1_physical.py --build '/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v1/vi_mode_1' --output '/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v1/run_mode_1'
python3 scripts/run_sol5_pipeline_v1_physical.py --build '/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v1/vi_mode_2' --output '/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v1/run_mode_2'
python3 scripts/run_sol5_pipeline_v1_physical.py --build '/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v1/vi_mode_3' --output '/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v1/run_mode_3'
```

## Verification and limits

- Native SOL5 build completed; existing expected oracle was reused and its hash is unchanged.
- The no-flag builder path does not enter the new code-generation branch. A control build with the current checkout was byte-compared with the older retry2 artifact: `expected.json` matched, while ROM/ELF differed because the current build includes newer `sol5_video.h` and `rsp_scaled_i4.S` source hashes. This does not indicate a default-path code change from this task.
- The patcher checked all four ROMs against the base and found no changed bytes outside the four-byte mode-word range.
- `validate_build()` from `run_sol5_pipeline_v1_physical.py` accepted each variant directory; no console-related function was called.
- `audit_icache_hotset.py` was run on the common ELF. The audit is static and does not establish physical cache behavior or mode-specific ms/token.
- No physical captures, VI timing measurements, or ms/token predictions are included.
