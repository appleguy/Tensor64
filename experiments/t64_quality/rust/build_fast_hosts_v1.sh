#!/bin/bash
# Fastest-per-host builds (owner 2026-10-21: "Build the fastest for every host"): Mac = target-cpu=native; WRX80 Windows = cross-build with the WRX80 microarchitecture. Release profile: opt3, fat LTO, cgu=1, panic=abort. Output dirs under /Volumes/NVM/AI Agent Runtime/tmp/t64-data/.
export CARGO_HOME='/Volumes/NVM/AI Agent Runtime/toolchains/rust-win-cross/cargo'
cd "$(dirname "$0")"
CARGO_TARGET_DIR='/Volumes/NVM/AI Agent Runtime/tmp/t64-data/target-native' RUSTFLAGS='-C target-cpu=native' taskpolicy -b nice -n 15 cargo build --release --offline --locked && echo MAC_NATIVE_BUILD_OK
