# Capture-timed demo video

Offline Go + ffmpeg pipeline. Uses the existing `Markdown-Renderer/build/t64-md-preview` without editing or rebuilding another agent's renderer files. No GPU, SC64, console, network service, Python, or language-model inference is used.

```sh
tools/demo_video_v1/demo_video /Volumes/NVM/Tensor64-Private/demo-video-v1/l110-session
tools/demo_video_v1/demo_video verify /Volumes/NVM/Tensor64-Private/demo-video-v1/l110-session
```

The first command builds the native host binary, renders both videos and the print PNG, and checks the encoded frame timing. The second independently rechecks existing MP4s against the capture. Flags precede the session path. `--speed 2` produces a visibly labelled speed change, including the optional PIP. Default is recorded time, with the Count clock's calibration caveat visible.

All durable outputs go to `<session-dir>/demo_video/`. Its generated README links the videos, print image, source Markdown, timing proof, field bindings, input hashes, and capture-derived receipt. Generated state Markdown and PNGs remain there for inspection. Keep the session directory on NVM outside Git. Private raw telemetry, model files, and videos are never committed.

See [the convention handoff](../../docs/convention/README.md) for the L110 artifacts, input formats, receipt binding, PIP sync, and replacing the source with T-13.

The launcher detects the actual Mac Pro's Apple M2 Ultra and uses `GOARM64=v8.5`, a single ARM64 binary, disabled cgo, stripped symbols, and offline module resolution. Other CPUs require an explicit `T64_DEMO_GOARM64` selected after hardware detection. Go caches and scratch live under NVM; compiled binaries live under `Tensor64-Private/demo-video-v1/runtime`. `T64_DEMO_RUNTIME` and `T64_DEMO_GOCACHE` can relocate these on NVM.

Focused verification (keep temporary files on NVM):

```sh
cd tools/demo_video_v1
export TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp
export GOTMPDIR=$TMPDIR
export GOCACHE=$TMPDIR/t64-demo-go-cache
export GOARM64=v8.5 GOPROXY=off
go test -race ./...
go vet ./...
```

Tests cover SRAM corruption, Count wrap, nonuniform timing, prefill/prompt gaps, missing and refreshed receipts, and actual MP4 verification including a deliberately early token. The encoder uses software libx264. Verification decodes every output frame's top-edge state marker and reads actual PTS with ffprobe; a token must appear at exactly `ceil(elapsed_Count / clock_Hz / speed * fps)`. A transition can be late by less than one frame and can never be early. Verification fails if output frame count, timestamps, state order, or input hashes differ.
