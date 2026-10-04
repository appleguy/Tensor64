# Cloud VM / toolchain / emulator map (for other agents), 2026-10-03

> Historical cloud-environment snapshot. It is not an active Tensor64 checkout or branch instruction; use only /Volumes/NVM/AI Coding Projects/Tensor64 on main. See docs/REPOSITORY_WORKFLOW.md.


Cloud container: Ubuntu 24.04.4, x86_64, 4 cores, 15 GB RAM, ~250 GB disk (per-session allowance; deletes free it).
It **reboots while idle between turns** (3 reboots seen in ~3 h; boot-id changes, uptime resets): the disk
survives a reboot, processes do not (use `setsid nohup`, no background-waits across turns). A reclaimed
container loses everything outside git. Heartbeat: `/home/user/hb.sh` -> `/home/user/hb.log` (restart it after a
reboot; it is not auto-started). Session hook feedback requires committing/pushing untracked files.

| Component | Location | Notes |
|---|---|---|
| Repo (work tree) | `/home/user/Tensor64` | GitHub `appleguy/Tensor64`, branch `claude/exciting-goodall-pnep0d` (descends from `smol-e2e-decoder`); push there only. |
| Mac Pro canonical checkout | `/Volumes/NVM/AI Coding Projects/Tensor64` on `Scotts-Mac-Pro.local` | Not reachable from this VM except via Desktop Commander (deviceId `3ba7417a-46df-423e-b34d-8bf3a5f308ca`); `main` @ `b6df320`, uncommitted tree: never reset/clean. |
| N64 toolchain (installed) | `/opt/n64` (343 MB, stripped) | libdragon `e356bf3` + mips64-elf gcc 16.2.0/binutils 2.45/newlib; use `export N64_INST=/opt/n64 PATH=/opt/n64/bin:$PATH`. Tools: `mkdfs`, `n64tool`, `mkasset`, `audioconv64`. |
| Toolchain source + build tree | `/home/user/dragonminded/libdragon` (9.2 GB incl. `toolchain/` gcc build) | Only needed to rebuild the toolchain (~1 h; `tools/build-toolchain.sh`, resume script `tools/resume-toolchain.sh`); safe to delete to free disk since the cache exists. |
| Cached toolchain/emulator/pack | repo `toolchain-cache/` | `restore.sh` restores `/opt/n64`, Ares rundir and the Falcon pack in seconds (zstd). Needs `zstd` (apt) and Ares runtime libs. |
| Ares emulator source | `/home/user/ares-emulator/ares` (v148, tag `v148`) | cmake/ninja; cores=n64 only. |
| Ares build dir / binary | `/home/user/ares-build` (197 MB), binary `/home/user/ares-build/rundir/bin/ares` | Needs `Xvfb :99` and `--setting Audio/Driver=None`; HOME=`/home/user/aresHome` holds its settings. |
| Ares runner | `benchmarks/n64/tools/run_ares.sh <rom> <name> [timeout]` | Patches ROM ID `NZL` for 32 KB SRAM, polls the `.ram` save for `SMOL_RUN_DONE`, prints log. Runs live in `/home/user/data/runs/`. Run one at a time. |
| Python venv | `/home/user/venv` | mlx, mlx-lm, transformers, huggingface_hub, numpy (system numpy is broken). Only for exporting packs / MLX reference. |
| Model data | `/home/user/data/falcon-h1-tiny-90m-instruct` (HF snapshot, rev e6389502), `/home/user/data/falcon-h1-tiny-90m-g64` (MLX q4 g64), `/home/user/data/falcon/falcon-h1-tiny-90m-g64.t64f` (pack, sha256 `4f52583b...f00237`) | Rebuildable: see `docs/HANDOFF_FALCON_H1_2026-10-02.md`. |
| ROM build dirs / ROMs | `/home/user/data/build_*`, `/home/user/data/*.z64` | Disposable; `make BUILD_DIR=/home/user/data/build_x ...` (no `-` in the name). |
| Pre-installed browser | `/opt/pw-browsers/chromium` | Not used here. |

Quick restore after a container reset: clone repo; `apt-get update && apt-get install -y zstd xvfb libgtk-3-dev
libsdl2-dev libgl1-mesa-dev libvulkan-dev mesa-vulkan-drivers libasound2-dev libpulse-dev libudev-dev libopenal-dev
libxrandr-dev libxv-dev libgtksourceview-3.0-dev libao-dev imagemagick`; `toolchain-cache/restore.sh`;
`Xvfb :99 &`; build with the commands in `docs/HANDOFF_FALCON_RSP_SCAN_2026-10-03.md`.
Do not `pkill -f` patterns that appear in your own command line (it kills your shell).
