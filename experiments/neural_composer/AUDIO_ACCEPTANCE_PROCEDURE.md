# Neural Composer audio-only physical acceptance

## Readiness

**Status on 2026-10-26: blocked.** No independent audio input/capture device
is recorded for the Mac. The current host audio inventory lists output devices
only, and the lane task records no capture path. A released Lane H console slot
is also required. The lane must not file a console request until the independent
capture input is connected and verified; only the console runner touches the
physical N64.

For the public audio-only demonstration path, use the deterministic procedural
score produced by `n64/make_demo.py`. The current trained checkpoint and any
NES-MDB-derived inputs remain private with `research-only-unverified` status.
This proposes a procedural source for a demo and makes no rights determination.

## Preconditions

1. A Lane H release for this specific bounded run, with no active console job.
2. A working, independent stereo input from the N64's deployed audio output
   path into an external capture interface. Confirm both channels record N64
   output and that the input is not a software loopback of the host.
3. A capture application that can record uncompressed stereo PCM. Configure the
   interface's fixed native rate, preferably 48 kHz / 24-bit; record the exact
   device, input path, rate, bit depth, gain, and application version. Do not
   apply noise reduction, automatic gain, or other post-processing during the
   evidence capture. The ROM requests 32 kHz audio from libdragon.
4. Private output storage under
   `/Volumes/NVM/Tensor64-Private/working/`. Keep raw audio, console logs, ROM,
   ELF, and per-run receipts there.

## Build and capture

Run from the leased/canonical Tensor64 checkout chosen by the console runner.
Start with `scripts/check_upstream_main_only.sh`, run the host preflight, then
build **S0/RSP0**:

```sh
PATH=/Volumes/NVM/AI_Agent_Runtime/python/default/bin:$PATH \
  make -C experiments/neural_composer/n64 test
make -C experiments/neural_composer/n64 native \
  T64_SHAPE_STEPS_PER_SECOND=0 NC_RSP_ENABLE=0
shasum -a 256 experiments/neural_composer/n64/neural_composer_audio_s0_rsp0.z64
```

Before upload, confirm `n64/main.c` calls `t64_crash_recovery_install()` as its
first executable statement. The current ROM uses the original procedural
16-bar score, four oscillator voices, 32 kHz output, and the libdragon RSP
audio mixer. It reports CPU service deadlines; those are not AI-buffer
underruns.

1. Start external stereo capture and record its device/path/configuration. Leave
   the input chain and capture settings fixed through the run. Retain the raw
   PCM file and its SHA-256.
2. The console runner acquires
   `sc64_session("Neural Composer S0/RSP0 audio-only acceptance; <=10min",
   wait_timeout=..., hold_timeout=..., preflight_ping=True,
   teardown_reboot=True)`. Use the shared SC64 session manager and the current
   Lane H upload/debug helpers; do not upload or reset outside that session.
3. Upload only the hash-pinned S0/RSP0 ROM. Verify the `T64COMPOSER,READY` line
   reports 32,000 Hz and the expected score length, then capture ten continuous
   minutes of playback. Preserve the full timestamped debug log and do not
   treat `late_service` as an audio-dropout measurement.
4. Use the same deterministic score loop to compare captured pitch, noise,
   channel balance, and transitions with the host renderer. Before judging the
   ten-minute file, define the discontinuity detector and threshold against a
   short known-stable capture; retain that baseline and the unprocessed PCM.
   Record suspected dropouts with timestamps and an independent listening
   review. Acceptance requires zero observed playback discontinuities
   attributable to the player.
5. Save the console/cart identity when available, region, Expansion Pak state,
   ROM and ELF hashes, source revision, build flags, capture device/settings,
   UTC and Pacific start/end times, raw PCM hash, debug-log hash, detector and
   threshold, observed anomalies, and uncertainties in a private run receipt.
6. Release the console and let the session teardown park/recover it immediately
   after the bounded capture.

## After S0

Only after S0 passes, and after another explicit Lane H release, run the
roadmap's single-variable S4/S8/S16/S24 **CPU-shape** controls. The existing
ROM has four real voices; 8/16/24-voice mixer behavior is not covered. Try
S0/RSP1 only after those controls and audio acceptance, and preserve it as a
separate physical probe. The Ares GRU/RSP numerical receipt establishes
functional guest behavior only; it supplies no physical latency, coexistence,
or audio-continuity evidence.
