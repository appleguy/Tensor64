# T-17 mock implementation evidence

- `GOARM64=v8.5,crypto CGO_ENABLED=0 GOPROXY=off go test ./...`: passed.
  Tests cover A/B/A order and block CI, busy flock without mock invocation,
  partial failure and flock release, stale metadata, bundle hashes, fake `pc`,
  synthetic nightly drift and healthy silence, and embedded schema parity.
- `GOARM64=v8.5,crypto CGO_ENABLED=0 GOPROXY=off go vet ./...`: passed.
- Mac Pro Mac14,8, Apple M2 Ultra, macOS 27.0.1; Go 1.27.3. `file` reports
  one Mach-O arm64 executable. `go version -m` confirms `GOARM64=v8.5,crypto`,
  `GOOS=darwin`, `GOARCH=arm64`, and `CGO_ENABLED=0`. Disassembly of
  `main.studentCritical` shows ARM64 instructions. No GPU is used.
- Native binary: `/Volumes/NVM/Tensor64-Private/working/hilplan/T-17/hilplan`
  SHA-256 `d89b08fbfb92763e49f18037b0f08bf2fc607524f90e3e54be3e20ca2a3224e8`.
  Built with `-buildvcs=false` because the canonical tree is concurrently
  shared and dirty; source provenance is the T-17 commit containing this file.
- Evidence is synthetic, UNCLEAN, and does not validate physical timing,
  telemetry, ROM readback, live admission, G1, or a real SC64 transport.
  Live service remains disabled pending T-18 and subsequent integration.
