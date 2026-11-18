# FPGA-profiler-armed decoder variant (spec for Web item 39)

Goal: per-unit PI-window timeline of one token of e79a90fa-class decode. Helper: `t64_fpga_prof.h` (this dir).
Flag: `--g3-fpga-prof` (default off; ROM byte-identical when off; t75 token IDs and CRCs exact when on).

1. Needs bitstream 4d450c6e867a on the combined SC64 image (JED d6458545, package 9ca3d066); `t64prof_unlock()` once at start (fall back to off, one `T64PROF,ERROR` line, if it fails).
2. Sample plan, declared from token index, not wall time: token t arms exactly one unit `u = t mod NUNITS` (NUNITS = layer-phase list: attn_kv, o_proj, router, expert ffn x2, head, sampler, ...); other tokens run unarmed. Unit boundaries are the existing ring passes/G3_BUSY_CHAIN checkpoints.
3. Per unit: `t64prof_arm()` before the unit's first PI DMA issue, `t64prof_stop()` after its last PI DMA completes. Hardware keeps only 4 windows; a long unit overflows (`loss>0`): split into sub-units or record first/last windows and report `loss`/`first_loss`/`last_loss`. Never claim full coverage when loss>0.
4. Dumping costs PI reads (about 70 per record set): do it after the token's timing window closes (after the G3_SUSTAINED_TOKEN stamp), buffered in RDRAM, one line set per token tagged `tok=N,unit=NAME`. Armed tokens are excluded from ms/token statistics; ms/token must still be reported from unarmed tokens (profiler is timing-transparent: mode 3 vs 4 in sc64_profiler_probe).
5. Pass: 128/128 token IDs and CRCs equal expected-t75.txt on both armed and unarmed runs; at least NUNITS armed tokens with `status` bits 14 clear and records>0; decode with `decode.py` (accepts the extra tag field; adapt regex).
6. Record firmware (JED d6458545, package 9ca3d066, v2.20.2) with every capture. Console only via sc64_session; ROM must carry T64STATUS1.

### Tagged acceptance boundary

Use `decode_multi.py` for tagged streams and the Tick
`codesign/tick_e2e/probe_attn_chunk/parse_probe.py fpga` command for captures
with timing summaries. Both use the same strict tagged parser. It requires
an actual newline-terminated `T64PROF,DONE` in the capture, exact active
sample tags and record counts, and no profiler lines after DONE. Tick also
requires a matching armed/skip summary and nonzero unarmed count and clock.
Zero-window samples and explicit skips are tracked separately; a loss
counter is not converted into missing-window timing. The older tagged
decoder fabricated DONE for each group even when the input stream never
completed; do not treat results produced that way as accepted captures.

This is log-integrity validation, not firmware, ROM, sample schedule, or
physical provenance. Independently pin the console capture, firmware and
ROM artifacts and compare all required IDs and CRCs before adopting a timing
model. No console, SC64, or flash procedure was exercised by these tests.
