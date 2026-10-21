# Windows GNU cross-build

Built on the Mac Pro (aarch64 macOS) on 2026-10-21. The owner later canceled all WRX80 installation and execution; no WRX80 action was taken. The portable toolchain, downloads, caches, and Cargo target directory used for this cross-build are under `/Volumes/NVM/AI Agent Runtime/`.

## Toolchain and inputs

- Rust: `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, host `aarch64-apple-darwin`; `x86_64-pc-windows-gnu` target installed.
- rustup: `1.29.1`; installer SHA-256 `ec1b9233e7f72990ecd8e62063fa7f6c3dfc2bec8e97f88bff165f9100ac696a`.
- Rust channel manifest: `rust-channel-1.99.1.toml`, SHA-256 `fb152be80975c194aa5fc684b2aec3a6e14e2b855efe2faa4e5f8ae6e590f463`.
- Zig: official macOS aarch64 release `0.17.0`; archive SHA-256 `b607e9b9234790a008116ae5bdb71c6243b84b9fb42a53a9e70fde41c06c536a`.
- `Cargo.lock` SHA-256: `e0002ba9a94098dcaba55f29e43936ecb4402f965a958c88f4feadbe3df4fc13`.

## Build command

From the repository root, with the toolchain variables set to visible NVM paths:

```sh
RUSTUP_HOME='/Volumes/NVM/AI Agent Runtime/toolchains/rust-win-cross/rustup' \
CARGO_HOME='/Volumes/NVM/AI Agent Runtime/toolchains/rust-win-cross/cargo' \
CARGO_TARGET_DIR='/Volumes/NVM/AI Agent Runtime/tmp/t64-data-rust-target' \
ZIG_GLOBAL_CACHE_DIR='/Volumes/NVM/AI Agent Runtime/toolchains/rust-win-cross/cache/zig' \
CARGO_BUILD_JOBS=1 \
CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER='/Volumes/NVM/AI Agent Runtime/toolchains/rust-win-cross/wrappers/x86_64-w64-mingw32-gcc' \
CC_x86_64_pc_windows_gnu='/Volumes/NVM/AI Agent Runtime/toolchains/rust-win-cross/wrappers/x86_64-w64-mingw32-gcc' \
CXX_x86_64_pc_windows_gnu='/Volumes/NVM/AI Agent Runtime/toolchains/rust-win-cross/wrappers/x86_64-w64-mingw32-g++' \
RUSTFLAGS='-C target-feature=+crt-static' \
'/Volumes/NVM/AI Agent Runtime/toolchains/rust-win-cross/cargo/bin/cargo' \
  build --release --locked --target x86_64-pc-windows-gnu \
  --manifest-path experiments/t64_quality/rust/Cargo.toml
```

The small target linker wrappers call the official Zig compiler with `-target x86_64-windows-gnu -nostartfiles -static`. They filter the cc-rs target spelling that Zig does not accept and remove GNU/MSVC runtime-library requests that are not needed with Zig's CRT. C and C++ wrappers are both used because `onig_sys` and `esaxx-rs` compile native sources. `RUSTFLAGS` requests a static CRT for Rust; inspection shows the linked C dependency still imports Windows API-set UCRT names. The PE has no MinGW runtime DLL dependency, but should not be described as a no-import, fully self-contained executable. No Homebrew package, system PATH change, or user-home toolchain/cache was used.

For reproducibility, the C wrapper at `wrappers/x86_64-w64-mingw32-gcc` is:

```bash
#!/bin/bash
export ZIG_GLOBAL_CACHE_DIR='/Volumes/NVM/AI Agent Runtime/toolchains/rust-win-cross/cache/zig'
args=()
for arg in "$@"; do
  case "$arg" in
    '--target=x86_64-pc-windows-gnu') ;;
    '-Wl,-Bdynamic') args+=('-Wl,-Bstatic') ;;
    '-nodefaultlibs'|'-l:libpthread.a'|'-lmsvcrt') ;;
    *) args+=("$arg") ;;
  esac
done
exec '/Volumes/NVM/AI Agent Runtime/toolchains/rust-win-cross/zig/zig-aarch64-macos-0.17.0/zig' cc -target x86_64-windows-gnu -nostartfiles -static "${args[@]}"
```

The C++ wrapper at `wrappers/x86_64-w64-mingw32-g++` is identical except its final command is `exec '<ZIG>/zig' c++ -target x86_64-windows-gnu -nostartfiles -static "${args[@]}"`, with `<ZIG>` equal to `/Volumes/NVM/AI Agent Runtime/toolchains/rust-win-cross/zig/zig-aarch64-macos-0.17.0`.

The output was copied to the ignored distribution directory:

`experiments/t64_quality/rust/dist/t64-pipeline-rust-v1-x86_64-pc-windows-gnu.exe`

SHA-256: `2be3eb2c9a88141db89b9d2b516b8221f562be7c3e8d24d1f407e5c5577a73bb`.

## Validation and limits

`file` identifies the artifact as a PE32+ console executable for x86-64 Windows. `objdump -p` lists Windows system imports (`advapi32.dll`, `bcrypt.dll`, `kernel32.dll`, `ntdll.dll`, `userenv.dll`, `ws2_32.dll`) and Windows API-set imports, including `api-ms-win-crt-*`; no MinGW runtime DLLs are imported. The Mac does not have a Windows runtime and the owner canceled WRX80 execution, so the PE was not run. The final one-job cross-link took 47.61 s; Zig printed two linker-option warnings for options it ignored. The native Mac parity and speed checks are reported in `docs/research_notes/2026-10-21_rust_windows_speed_results_v1.md`.

Earlier link attempts using Zig's direct `x86_64-pc-windows-gnu` spelling failed because Zig expects `x86_64-windows-gnu`; a gnullvm build was also tried but is not the delivered target. The final exact GNU target linked successfully after routing CRT startup and native C/C++ linkage through the wrappers above.
