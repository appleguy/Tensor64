#!/bin/bash
# WRX80 = AMD Ryzen Threadripper PRO 5955WX (Zen 3): Windows GNU cross-build tuned for znver3 (fastest for that host; same command as windows_build.md + target-cpu). Output: /Volumes/NVM/AI Agent Runtime/tmp/t64-data-rust-target-znver3/x86_64-pc-windows-gnu/release/
T='/Volumes/NVM/AI Agent Runtime/toolchains/rust-win-cross'
cd "/Volumes/NVM/AI Coding Projects/Tensor64"
RUSTUP_HOME="$T/rustup" CARGO_HOME="$T/cargo" CARGO_TARGET_DIR='/Volumes/NVM/AI Agent Runtime/tmp/t64-data-rust-target-znver3' ZIG_GLOBAL_CACHE_DIR="$T/cache/zig" CARGO_BUILD_JOBS=2 \
CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER="$T/wrappers/x86_64-w64-mingw32-gcc" CC_x86_64_pc_windows_gnu="$T/wrappers/x86_64-w64-mingw32-gcc" CXX_x86_64_pc_windows_gnu="$T/wrappers/x86_64-w64-mingw32-g++" \
RUSTFLAGS='-C target-feature=+crt-static -C target-cpu=znver3' taskpolicy -b nice -n 15 "$T/cargo/bin/cargo" build --release --locked --target x86_64-pc-windows-gnu --manifest-path experiments/t64_quality/rust/Cargo.toml && echo WIN_ZNVER3_BUILD_OK
