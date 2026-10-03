# Build cache
`restore.sh` (about 5 s) restores the stripped libdragon toolchain (/opt/n64), the Ares rundir and the Falcon pack.
ROM rebuilds are incremental `make BUILD_DIR=/home/user/data/build_x ...` (~30 s cold with the toolchain restored).
Ares source rebuild (if the rundir is lost/incompatible): see docs/HANDOFF_FALCON_H1_2026-10-02.md.
