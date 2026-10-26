# Tick FFN960 state-gap ROM build proof

Built after preregistration commit `a0bcbdb2`; the prediction note remains unchanged. Both commands were CPU/build work only. Neither command opened the console or uploaded a ROM.

## Builds

The two variants use the same G5 × 2 × R2, F960, real Engram, fast-PI, text-pad configuration as the existing physical F960 baseline. The output roots are both 62 characters, matching the old F960 root so path length does not differ between binaries.

```text
python3 scripts/build_heldout_x5_v6.py --builds g5l2 --engram real --pi-fast --text-pad 8192 --ffn 960 --ffn-state-gap-after-gate 4096 --output-root /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/a_prime/ffn0964
python3 scripts/build_heldout_x5_v6.py --builds g5l2 --engram real --pi-fast --text-pad 8192 --ffn 960 --ffn-state-gap-after-gate 8192 --output-root /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/a_prime/ffn0968
```

| Gap | ROM build ID | ROM SHA-256 | ROM bytes | RDRAM estimate |
|---:|---|---|---:|---:|
| 4,096 B | `t64rom1:x5v6g5l2realf96042b798f63b95eeb3b3` | `58bac3a58594e674b8f4c991c539ca783dd4295538a2e647d6dbc423256926e6` | 13,582,336 | 6,567,328 B |
| 8,192 B | `t64rom1:x5v6g5l2realf96060a67dad7b09dbd180` | `98a3f158f39b92ca1a3cbee9bda64e9a8bb2a975e7b833f126b729b001afdf20` | 13,582,336 | 6,571,424 B |

For comparison, the existing zero-gap ROM is 13,582,336 bytes with a 6,563,232 B estimate and SHA-256 `635d1933da9305e386fbf0b72f414e5a6e6a7eef9aa276c424c548fe95620030`. Each estimate rises by exactly the configured gap; both stay below the builder's 7,597,480 B strict estimate tier. These are build estimates, not measured physical high-water values.

## Layout and correctness checks

- Both manifests record the requested `ffn_state_gap_after_gate_bytes`, scope it to unused zero-initialized `e_state` storage between `gate` and `up`, and retain `-DE_F_CFG=960`.
- `mips64-elf-nm -S` reports the static `state` symbol as `0x6dd80` bytes for zero gap, `0x6ed80` for 4,096 B, and `0x6fd80` for 8,192 B: the compiled state grows by the requested amounts.
- The `expected.json` host-oracle files are byte-identical for the old zero-gap build and both variants (SHA-256 `f7e1c6ed86677c4227905682d3db20177c70b99e447fcaa33cc05f340b0a750c`). The build-generated p5_steady oracle is unchanged.
- The builder's static I-cache alias audit reports `any_overlap: false` for both variants across its four registered hot-kernel/`lrintf` pairs. This audit is limited to those static pairs. The 8 KiB build moves `e_state_reset` and later code by 32 bytes relative to the zero-gap build; dynamic I-cache timing is still unmodeled and remains a possible confound.

The preregistered cache-index signature is intact in the compiled layouts. The 4 KiB state gap changes the data layout after `gate`; the 8 KiB gap has the full 512-line D-cache index period. These ROMs are ready for the console-runner lane after its current 1024/1088 batch. The predictor lane has not read that batch's stage table and has not run these ROMs on hardware.
