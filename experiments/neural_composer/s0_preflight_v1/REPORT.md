# Composer S0/RSP0 recorded preflight — incomplete

**Acceptance is blocked.** A CPU-only Ares build, host reference, sample analyzer,
tests, chirp generator and physical capture protocol are implemented. The long
run produced **310.289 seconds, not 600**, and the current detector **misses a
20-ms repeated segment in the actual capture**. No physical acceptance, zero-
underrun certification, GPU run, WRX80 action or console access occurred.

The issue's stop-after-two-identical-failures rule ended repeat-control retries.
The platform then interrupted the run; the retry heartbeat preserved these
results and completed the evidence/commit handoff without restarting tests that
had already failed twice.

## Build and source identity

The recorded S0/RSP0 artifact is 229,376 bytes, SHA-256 prefix `62fa8efc1c6e`.
The fresh private build is also 229,376 bytes, prefix `a688cca7852c`.
It uses S0/RSP0, the original algorithmic 768-row / 32-second T64S score, and
first-executable-statement crash recovery. Native parser, sample clock, synthetic
GRU geometry, RSP packing/reference, fixed-point arithmetic and SHA tests pass.

The shared crash-recovery source changed in `80422a0b`: it adds a pre-crash cleanup
hook. Compared with the older ELF, this rebuild adds **96 bytes of text and
8 bytes of BSS**. Rebuilding with historical crash source from `41c2b927` restores
the older section sizes and symbol addresses, but yields prefix `ff0c90a1762b`
rather than the recorded hash. Its first byte difference is at ROM byte 173,047,
after the preceding identical payload; embedded symbol/debug metadata also
differs. The remaining historical hash difference is **not fully attributed**.
Do not equate either rebuild with the recorded ROM. The capture uses only the
fresh `a688cca7852c` ROM, without an SRAM header or chirp patch.

Installed MIPS GCC is 16.2.0; SDK flags select VR4300 / o64. The host is Apple M2
Ultra / arm64. The CPU-only Ares frontend compiles with `-mcpu=apple-m2`, and the
Go analyzer has verified `GOARM64=v8.5` build metadata and arm64 disassembly.
Existing Ares static archives are reused from the local `t64-rsp-profiler`
checkout, whose inspected HEAD is `58368258`; their actual byte hashes and
selected AI source hashes are in `build.json`. The reused archives' exact build
revision is not established by that checkout label alone.

## What was recorded

The frontend disables GPU acceleration and uses no window, host audio device,
SC64 transport or global emulator settings. A private AI translation-unit copy
adds a tap immediately before `stream->frame` in `AI::main`, after `sample()`.
It records **every DAC output sample**, including decay output when DMA is empty,
before frontend resampling. Acceptance analysis reads only the PCM sample stream;
the separately retained FIFO diagnostic cannot clear an underrun.

| Run | Result |
| --- | --- |
| Short boot | 256,048 stereo frames, 32,006 Hz, exactly 8 s; emulator wall 12.708 s |
| Requested 600 s | 9,931,124 stereo frames, 32,006 Hz, **310.2894457 s**, 39,724,540-byte WAV; emulator wall 489.512 s; frontend exit 7 |
| Duration failure | `requested_600_analysis.json` exits 1: capture shorter than required music duration |
| Partial descriptive analysis | `partial_310_analysis.json` passes the current automated screens for the first 310 s; this cannot establish acceptance because the repeat control fails |

The long-run guard uses `60*(seconds+15)` calls to `cpu.main()`. Its assumption
that each return represents one 60-Hz frame is false in this execution: the DAC
sample count reaches only about half the target before the guard fires. This is
a **capture-harness truncation**, not an observed player underrun. Replace that
guard with a DAC-frame target and an independent bounded wall timeout before
another long run. Preserve the current failed WAV instead of overwriting it.

The host reference is the existing `audio.py` renderer applied to the same
32-second procedural T64S score. It intentionally differs in phase, attack,
panning and noise: the ROM repeats a 32-sample noise table; the host advances a
pseudorandom generator. Bit-identical waveform comparison is inappropriate.

## Partial measurements and their limits

For the first 310 seconds, the current sample detector reports no suspects.
This is **not reliable evidence of zero repeats**, because an injected repeat
escaped it. Median one-second host spectral cosine is **0.95490**, minimum
**0.94241**. The fitted spectral alignment drift is **−343.3 ppm**, with p95
anchor residual **11.60 ms**; this is an emulator/analysis alignment estimate,
not a physical DAC-clock measurement. Nine complete 32-second wraps are covered.

| Voice | Expected changes | Flux candidates | Median / p95 absolute offset |
| --- | ---: | ---: | ---: |
| P1 | 2,479 | 2,452 | 20 / 40 ms |
| P2 | 77 | 77 | 30 / 50 ms |
| TR | 1,239 | 1,239 | 20 / 50 ms |
| NO | 2,479 | 2,479 | 30 / 50 ms |

These are score-conditioned **mixture spectral-flux proxies**, found within a
bounded −30/+50-ms search. They do not isolate voices or prove every expected
onset; the missing P1 candidates remain unexplained. The 64-ms analysis window
and buffer-boundary sequencing limit timing interpretation.

Capture-minus-host normalized spectral-band differences are **+0.30, −0.60,
+0.82, +2.29, +3.23, −6.84 dB** for 0–100, 100–300, 300–1,000, 1–3k, 3–6k,
6–16k Hz. Stereo RMS is **−27.51 / −28.20 dBFS**; no sampled clipping is found.
There are no silent bars, so neither the music nor its host reference identifies
an independent idle noise floor. The physical protocol requires a separate
five-second, connected, same-gain idle recording, supported by `--idle` and
`--require-idle`.

## Negative controls and verification

The original oversensitive detector rejected legitimate square-wave bass
plateaus. The fixture's lowest bass can legitimately hold a value for about
11.5 ms; the current held-sample threshold is 16 ms, while both-channel silence
starts at 2 ms. A synthetic natural-bass regression now passes.

The current repeat detector hashes a short prefix and confirms an eight-ms exact
match, looking back no more than 200 ms and requiring varied stereo samples.
Despite passing its generated noisy-fixture unit test, it **passes** the actual
eight-second Ares recording after a **20-ms repeat at 5 s**. Two consecutive
actual-capture control attempts returned exit 0 instead of the required exit 1.
The latest failing pair is retained as `injected_repeat_8.wav` and
`negative_repeat_8.json`. A short-prefix collision/overwrite or low-diversity
match selection is a plausible cause, not a confirmed diagnosis.

The actual eight-second gap control exits 1. Earlier hold/delete controls also
exit 1, but their retained receipts predate the last detector changes and are
not presented as final-version validation. An early `manifest_8.json` similarly
belongs to the superseded detector and included a then-live capture: **do not
use it as the final hash manifest**. The final `SHA256SUMS` hashes closed files.
The verifier now selects only its own closed capture/control files for hashing.

`go test ./...`, `go test -race ./...` and `go vet ./...` pass. Tests cover WAV
16-/24-bit decoding, malformed inputs, FFT numerics, synthetic gap/repeat/hold,
trailing silence, gain/rate changes, natural bass plateaus and idle-noise rules.
Those unit checks do not override the failed real-capture negative control.

## Evidence, handoff and next action

Private evidence root:
`/Volumes/NVM/Tensor64-Private/working/composer_s0_preflight_v1/`.
The eight-second WAV hash prefix is `41d4ae8a6371`; the truncated long WAV is
`7c89ac9c0dc9`; the host-reference WAV is `f2f447f72e71`. Full hashes are retained
in `SHA256SUMS`.
Retain this entire group: raw WAVs, injected WAVs, host reference, chirp, ROM/ELF,
private source snapshots, compiler argv/stdout/stderr, Ares hook and executable,
analysis JSON, `build.json`, `SHA256SUMS`, and issue/closeout receipts. No deletion
timer is set. Raw audio and binaries are not committed.

The initial execution's measured wall time was **1,069.606 seconds** before the
platform interruption; the final issue comment includes the retry/closeout
wall contribution. The long emulator run itself took **489.512 seconds**.

The next assigned seat should first reproduce the saved repeat false negative
without a new capture, replace the fragile matching logic with a failing
regression for that case, and qualify gap/repeat/hold/delete controls. Then fix
the frontend's VI-return guard and record a new, separately stored **600-second**
capture. Re-run the same analyzer and update this report with every anomaly's
diagnosis, actual hashes, onset uncertainties, wraps and noise-floor limits.
Only then is `physical_protocol.md` dry-run qualified. No procurement, owner
question, console reservation or physical action is needed to unblock this work.
