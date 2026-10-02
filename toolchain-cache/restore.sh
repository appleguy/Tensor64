#!/bin/bash
# Restore the cached libdragon toolchain (/opt/n64) and Ares binary after a VM reset.
# Built from libdragon e356bf3 (gcc 16.2.0) and Ares v148 on x86_64 Ubuntu 24.04.
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
command -v zstd >/dev/null || apt-get install -y -qq zstd >/dev/null
zstd -dc --long=27 "$D"/n64-toolchain.tar.zst | tar -x -C /opt
mkdir -p /home/user/ares-build && zstd -dc "$D"/ares-rundir.tar.zst | tar -x -C /home/user/ares-build
echo "restored /opt/n64 and /home/user/ares-build/rundir"
echo "also needed: apt xvfb libsdl2/gtk runtime libs for Ares (see docs/HANDOFF_FALCON_H1_2026-10-02.md)"
mkdir -p /home/user/data/falcon && zstd -dqf "$D"/falcon-h1-tiny-90m-g64.t64f.zst -o /home/user/data/falcon/falcon-h1-tiny-90m-g64.t64f
sha256sum /home/user/data/falcon/falcon-h1-tiny-90m-g64.t64f   # expect 4f52583b...f00237
