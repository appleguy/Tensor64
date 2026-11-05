#!/usr/bin/env bash
# Run from any cwd. No downloads unless --download is explicitly supplied.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build/go-cache /Volumes/NVM/AI_Agent_Runtime/tmp/sco596-font-pareto
export TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp/sco596-font-pareto
export GOCACHE="$PWD/build/go-cache"
export GOPROXY=off GOSUMDB=off CGO_ENABLED=0
# This recorded build targets the verified Apple M2 Ultra host only.
[[ "$(uname -sm)" == 'Darwin arm64' ]] || { printf '%s\n' 'Set native build flags for this host first.' >&2; exit 1; }
[[ "$(sysctl -n machdep.cpu.brand_string)" == 'Apple M2 Ultra' ]] || { printf '%s\n' 'Recheck destination CPU flags.' >&2; exit 1; }
export GOOS=darwin GOARCH=arm64 GOARM64=v8.2,crypto
read -r -a ft_cflags <<< "$(pkg-config --cflags freetype2)"
read -r -a ft_ldflags <<< "$(pkg-config --libs freetype2)"
clang -O3 -mcpu=apple-m2 -arch arm64 -std=c99 -Wall -Wextra -Werror \
    "${ft_cflags[@]}" tools/raster.c "${ft_ldflags[@]}" -o build/raster
go build -trimpath -ldflags='-s -w' -o build/study .
./build/study "$@"
