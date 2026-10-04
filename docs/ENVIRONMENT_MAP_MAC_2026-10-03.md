# Mac Pro (arm64 macOS) toolchain / emulator map, 2026-10-03

> Current repository location and branch policy: use only /Volumes/NVM/AI Coding Projects/Tensor64 on main; see docs/REPOSITORY_WORKFLOW.md. The separate Tensor64-work checkout used during transition is to be removed after its changes are integrated.

Companion to `ENVIRONMENT_MAP_2026-10-03.md` (cloud Linux VM). The VM has no outside access; git is the only channel.
The VM's `toolchain-cache/` is x86_64 Linux and does **not** run here. The Mac has its own native toolchain.

| Component | Location | Notes |
|---|---|---|
| Native arm64 N64 toolchain | `~/.local/share/n64-toolchain` | gcc 16.2.0 `mips64-elf` (`--with-arch=vr4300`), binutils 2.45, newlib; `include/n64.mk`, `mkdfs`, `n64tool` present. Use `export N64_INST=$HOME/.local/share/n64-toolchain PATH=$N64_INST/bin:$PATH`. |
| Toolchain build tree | `~/libdragon-toolchain-build` (+ `.internal-verified-to-NVM-20261001`) | Only needed to rebuild; configured against brew gmp/mpfr/libmpc/isl. |
| libdragon SDK build | `~/tensor64-n64-build/libdragon` | Pre-built `libdragon.a`; older ROM/Ares bench logs (`ares-*.log`) live in `~/tensor64-n64-build`. |
| Ares | `/Applications/ares.app` | Run directly on a ROM. No `run_ares.sh` equivalent is verified on macOS: apply the same ROM header patch (bytes 0x3b-0x3d = `NZL`, so Ares maps 32 KB SRAM), then read the `.ram` save file with `strings` for `SMOL_RUN_DONE` / `SMOL_ERROR`. |
| Model pack | `data/falcon-h1-tiny-90m-g64.t64f` in the repo checkout | Native harness: `T64_PACK=../../data/falcon-h1-tiny-90m-g64.t64f` (relative to `benchmarks/n64`). |
| Native bit-exact harness | `benchmarks/n64` | See golden command in the codesign notes; needs no N64 toolchain. |

## Status (updated 2026-10-04)
- Toolchain binaries are present (mips64-elf-gcc 16.2.0); the Falcon hardware telemetry ROM builds on this host.
- An Ares telemetry run completed the Falcon smoke decode and all 60 PI_BLOCK plus four PI_DECODE_SLABS cases. The schema-3 SRAM payload passed extraction at 15,184 bytes, CRC-32 e8a1454e, sequence 9. This verifies the emulator persistence and parser path only; it provides no Ares-to-hardware accuracy estimate.
- Only /Volumes/NVM/AI Coding Projects/Tensor64 on main is current. The cloud VM rows above are historical environment notes, not active checkout instructions.
