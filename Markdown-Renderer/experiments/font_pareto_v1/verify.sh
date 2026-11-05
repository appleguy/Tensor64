#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash run.sh
export TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp/sco596-font-pareto
export GOCACHE="$PWD/build/go-cache"
export GOPROXY=off GOSUMDB=off GOOS=darwin GOARCH=arm64 GOARM64=v8.2,crypto
export CGO_CFLAGS='-O2 -mcpu=apple-m2 -arch arm64'
CGO_ENABLED=1 go test -race ./...
CGO_ENABLED=0 go vet ./...
file build/raster build/study > build/architectures.txt
go version -m build/study > build/go-settings.txt
otool -tv build/raster > build/raster-disassembly.txt
mkdir -p build/repeat-check
cp output/metrics.csv output/nearest_confusions.csv output/TABLES.md output/pareto.svg output/binary_assets.csv RESULTS.md build/repeat-check/
./build/study
for name in metrics.csv nearest_confusions.csv TABLES.md pareto.svg binary_assets.csv; do
    cmp "build/repeat-check/$name" "output/$name"
done
cmp build/repeat-check/RESULTS.md RESULTS.md
printf '%s\n' 'PASS: packing/metric/frontier tests, race check, vet, native build, and exact offline reproduction.'
