# Recorded execution environment

- HOST: Apple M2 Ultra Mac Pro, Darwin arm64, 24 physical/logical CPU cores. LSE, AES, SHA-256 and SHA-512 capabilities were queried locally and returned present. No GPU was used.
- C compiler: Apple Clang 21.0.0, `arm64-apple-darwin27.0.0`.
- Rasterizer flags: `-O3 -mcpu=apple-m2 -arch arm64 -std=c99 -Wall -Wextra -Werror`; FreeType include/link flags come from the installed `pkg-config freetype2`. Dynamic FreeType, not a bundled copy.
- FreeType headers: **2.15.0**; pkg-config version: `26.7.20` (the installed package's reported version; exact source font hashes are separately locked).
- Go: `go1.27.3 darwin/arm64`; `GOARM64=v8.2,crypto`, `GOOS=darwin`, `GOARCH=arm64`, `CGO_ENABLED=0`, `-trimpath`, stripped executable. Crypto and v8.2 primitives are supported by this M2 host. The Go runtime retains its normal safety dispatch; no custom fallback kernels are bundled.
- `file build/raster build/study` confirmed single-architecture Mach-O arm64 executables; `go version -m build/study` confirmed effective Go flags. `verify.sh` records machine-code/architecture inspection for the C executable and effective Go settings under `build/`.
- Builds and caches are local NVM files. Scratch uses `/Volumes/NVM/AI_Agent_Runtime/tmp/sco596-font-pareto`. `GOPROXY=off` and `GOSUMDB=off`; there are no external Go modules.

The compiled tools are host preparation tools, not N64 binaries. A different destination host must choose and verify its own native build flags. `run.sh` checks the recorded host to avoid silently using these flags elsewhere. Font rasterization may change with FreeType releases; preserve the measured raw assets and their hashes when comparing versions.
