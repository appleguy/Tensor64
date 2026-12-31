#!/usr/bin/env bash
# Offload command. All dependencies install in the disposable run directory.
set -euo pipefail
test ! -e build
mkdir deps
trap 'rm -rf -- deps build' EXIT
touch build.log tests.txt
curl -fLsS --retry 2 https://codeload.github.com/accellera-official/systemc/tar.gz/refs/tags/3.0.3 | tar -xz -C deps
curl -fLsS --retry 2 https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.12.0 | tar -xz -C deps
cmake -S deps/systemc-3.0.3 -B deps/systemc-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX="$PWD/deps/prefix" > build.log
cmake --build deps/systemc-build --parallel 4 >> build.log
cmake --install deps/systemc-build >> build.log
cmake -S deps/json-3.12.0 -B deps/json-build -DJSON_BuildTests=OFF -DCMAKE_INSTALL_PREFIX="$PWD/deps/prefix" >> build.log
cmake --install deps/json-build >> build.log
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/deps/prefix" >> build.log
cmake --build build --parallel 3 >> build.log 2>&1
ctest --test-dir build --output-on-failure > tests.txt
if [ "$#" -gt 0 ]; then
    cases=$1
    shift
    if [ "${1:-}" = "--freeze-and-check" ]; then
        python3 -B r7.py score build/detail_run "$cases" forecasts.json --forecast-only
        python3 -B r7.py score build/detail_run "$cases" scores.json --no-forecasts
    elif [ "${1:-}" = "--observer-r8" ]; then
        python3 -B r8.py check build/detail_run "$cases" "$2" observer-r8-scores.json
    elif [ "${1:-}" = "--occupancy" ]; then
        python3 -B occupancy.py check build/detail_run "$cases" "$2" occupancy-check.json level2-bus-prices.json
    elif [ "${1:-}" = "--buffered-writeback" ]; then
        python3 -B writeback.py build/detail_run "$cases" "$2" "$3" writeback-check.json
    elif [ "${1:-}" = "--expert-windows" ]; then
        shift
        for input in "$@"; do
            name=${input##*/}
            python3 -B expert_check.py score build/detail_run "$input" "${name%.json.gz}-edges.json"
        done
    else
        python3 -B r7.py score build/detail_run "$cases" scores.json "$@"
    fi
fi
