#!/bin/bash
# Restore the cached libdragon toolchain (/opt/n64) and Ares binary after a VM reset.
# Built from libdragon e356bf3 (gcc 16.2.0) and Ares v148 on x86_64 Ubuntu 24.04.
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
tar -xJf "$D"/n64-toolchain.tar.xz -C /opt
mkdir -p /home/user/ares-build && tar -xJf "$D"/ares-rundir.tar.xz -C /home/user/ares-build
echo "restored /opt/n64 and /home/user/ares-build/rundir"
echo "also needed: apt xvfb libsdl2/gtk runtime libs for Ares (see docs/HANDOFF_FALCON_H1_2026-10-02.md)"
