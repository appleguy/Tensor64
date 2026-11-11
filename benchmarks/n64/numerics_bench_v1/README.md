# Numerics CPU probe (partial)

This first ROM reuses the CPU pipeline identification probe's Count bracket,
case ordering, guard checks and output protocol. It measures single- and double-precision
add, multiply, divide and square root, plus paired single-to-double-to-single
conversions, with dependent chains or four independent
streams, two unrolled lengths and both cached and uncached instruction aliases.
Each case has a same-length NOP control and seven paired repetitions. Inputs
are exact 1.0 (add uses 0.0); this does not characterize other operand values,
rounding modes, exceptional values, or numerical accuracy. The bitwise oracle checks all four streams, including both halves of doubles. Fixed setup and call overhead remain in each bracket;
the control is not an exact pipeline-equivalent baseline. Conversion timings
cover both directions together, not either conversion in isolation. Raw start/end values
and validity statuses must be retained, and no model calibration follows from
an emulator run.

Build with `make N64_INST=<libdragon-prefix> BUILD_DIR=<scratch-dir> PYTHON=python3`.
The emitted `T64CPU` transcript is compatible in shape with the pipeline probe,
but has a distinct schema and case digest; its verifier and preregistration
must not be used as if this were the original ROM. Console use requires a
committed and digest-pinned build, bounded SC64 session, preserved raw capture,
and a complete validated transcript. This is not yet the complete requested
numerics, RSP, coordination or DMA probe family.

Offline transcript checks: `python3 verify.py --capture <raw-log> --case-list
<build-dir>/case_list.json --build-id <build-id> --output <new-json>`. This
checks framing, CRC, deterministic ordering, counts, status, result and
address consistency; it does not bind the capture to a ROM or verify exact
linked addresses. Bind ROM, build inputs, helpers and physical session
separately before using a result as hardware evidence.
