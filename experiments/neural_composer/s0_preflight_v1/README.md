# Composer S0/RSP0 recorded preflight

Host and **CPU-only Ares** evidence. No GPU, WRX80 or console use. See
`REPORT.md` for the outcome and `physical_protocol.md` for the later analog run.
The repeat negative control currently fails to reject its injected capture;
this is an incomplete preflight, not an accepted analyzer.
The frontend's VI-return bound also truncates the requested 600-second run at
310.289 seconds. Fix both defects before rerunning the intended recipe below.
All commands below run from this directory, offline, on the detected M2 Ultra.
Choose a new private output directory for another capture; retain prior evidence.

```sh
go run build.go PRIVATE_OUT build
go run build.go PRIVATE_OUT capture 8
python3 -m experiments.neural_composer.cli render \
  --score PRIVATE_OUT/stage/experiments/neural_composer/n64/build/shape0_rsp0/demo.t64s \
  --wav PRIVATE_OUT/host_reference.wav --seconds 32
GOARM64=v8.5 go build -ldflags=-s -o PRIVATE_OUT/analyze_capture .
go test ./...
go vet ./...
go run verify.go PRIVATE_OUT 8
go run build.go PRIVATE_OUT capture 600
go run verify.go PRIVATE_OUT 600
```

Run the Python command from the **Tensor64 repository root**; it reuses the
existing stdlib host renderer without introducing another synthesis oracle.
`build.go` copies the required repository sources into private staging, builds
the exact S0/RSP0 configuration, and reuses installed Ares static archives.
It patches only a private copy of Ares's AI translation unit to tap every DAC
sample **before** frontend resampling. The frontend disables GPU acceleration
and calls the CPU runner directly, without a window or audio device. Existing
global emulator sessions/settings are untouched. Captures begin at the first
nonzero audio sample; the requested integer-DAC-rate duration is the target,
and early truncation exits nonzero. The current long-run bound is defective as
described above and in the report.
The original ROM is not patched to add SRAM or an alignment marker.

The installed Ares build metadata and its local modifications are dependencies,
not a portable upstream release claim. Build argv, stdout/stderr, patched AI
source, binary hashes and raw WAVs stay in `PRIVATE_OUT`. `baseline` is an
optional historical crash-source rebuild diagnostic; it is not the capture ROM.
ROM compilation uses the SDK's VR4300 / o64 configuration; CPU-only frontend
compilation adds `-mcpu=apple-m2`. Go `v8.5` is for this verified M2 destination.
Recheck actual features and choose a separate native target on a different host.

`analyze_capture analyze` exits 0 when automated checks pass, 1 on an analysis
failure, and 2 for invalid inputs. `inject` produces gap/repeat/hold/delete
controls without modifying the original; `chirp` makes the prelude marker.
`verify.go` checks baseline exit 0 and all four negative-control exits 1, saving
full results and a SHA-256 manifest privately. The script does not read the
ROM's service counters or the frontend's FIFO diagnostic to clear underruns.

Limits: digital repeat detection needs ≥8 ms of varied exact PCM, with at least
three distinct stereo sample pairs, and looks back at most 200 ms. A square-only
repeat can be indistinguishable from valid synthesis. Natural bass plateaus are
allowed up to 16 ms; both-channel silence starts at 2 ms. Analog conversion
prevents exact repeat matching. Spectral timing and listening remain necessary.
The host synthesizer intentionally differs in panning, attack, oscillator phase
and pseudonoise. Score-conditioned per-voice timing uses mixture spectral flux;
it does not separate stems. Continuous music does not reveal a physical idle
noise floor. These limits remain visible in every analysis result.

The analysis stores aggregate spectral envelopes (six bands) and compares the
score using normalized note-frequency features from MIDI 24–84 at 10-ms hops,
64-ms windows. A coarse local alignment estimates drift and wrap behavior;
the physical operator must confirm initial onset because the melody repeats.
Onset flux windows span −30 to +50 ms around the expected event; their timing
statistics are **bounded-search proxies**, not independent proof of every note.
All thresholds and the additional manual physical pass rules are in the protocol.
