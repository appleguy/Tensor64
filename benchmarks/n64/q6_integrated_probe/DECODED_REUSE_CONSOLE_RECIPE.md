# SCO-223 Lead handoff — Q6 decoded reuse

**HOST build / UNCLEAN preregistration.** This is a future Lead-only PHYS
measurement. The assigned work did not use the console, acquire the SC64 lock,
upload a ROM or change hardware settings. No hardware bit-exact or speed claim
is made.

Use the current strict runner only after its offline candidate preflight passes
and after the Lead confirms the console is available. The ROM contains both
baseline A and candidate R overlays. Each acquisition is one boot and one
capture. At each of eight repetitions, 40 randomized `(M,q,condition)` cells
run as adjacent A/R pairs; pair order is A then R on even repetitions and R
then A on odd repetitions. The matrix, fixture, output checks, eight-repeat
median procedure, null subtraction, q=1/q=16 blocks, five conditions and
fixture-0 bank contents follow the integrated Q6 pilot. M=1 and M=8 R requests
use schedule A in the candidate overlay; only M=2 and M=4 are reuse runs.

Acceptance is: every output element matches the guest int64 oracle for both
overlays, all 8-repetition capture cases and readbacks pass the current runner
and verifier, and for M=2 (primary) plus M=4 (secondary) at q=1 in SP/RSP-only,
the median null-adjusted A-minus-R time is positive and greater than the larger
of the two series' median absolute deviations. The M=8 fallback is a same-ROM
control, not a speed test. Do not infer hardware bit-exactness from host or
emulator results.

Stop on any output mismatch, guard/error, missing or malformed completion,
failed readback, runner/preflight failure, or if the pre-registered median
criterion fails at M=2. Do not retry or add a second console run under this
preregistration. Preserve any failed capture as failed evidence. This recipe
does not authorize another console run; the Lead owns all physical execution.

The exact Lead command, with the ROM hash filled from the build receipt, is
stored in the private bundle's `run_command.txt`. It names an unused child of
the dedicated private Q6 decoded-reuse capture directory and the repository's
strict runner. Do not use a legacy probe-local execute script.
