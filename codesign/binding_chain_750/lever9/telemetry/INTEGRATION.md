# Telemetry integration gate — not capture-ready

Recovery verified all five compiled source hashes for each arm and the original A ROM. The historical B ROM is unavailable; this does not block fresh builds. `BUILD_LOCK.json` remains the strict historical lock. Do not retarget canonical selflinks. The retained A source archive is read-only; B source compatibility was verified by applying the schedule transformation.

`build_experimental.py` now injects the chain hook and bounded producer into the staged builder for either schedule; `stage_runtime.py` samples CP0 and PI/SP/MI status in the actual main/IRQ context and emits experimental big-endian wire records after chain quiescence. This is not capture-ready: final readers, poll/IRQ boundaries, authenticated framing, identity and chronology anchors remain unwired; four experimental ROMs compiled and linked, but none is capture-ready or physically verified. The older JSON validator is a proposed contract, not a parser of ROM output.

Actual ownership: chain events run either inside `p5_pi_isr` or in main under interrupt masking; `x5t_in_isr` denotes the former. `w7_chain_issue` advances `next_load` only on successful start; completion uses `pending_k`, and one logical load comprises sequential shared and expert transfers in A. Main's shared retirement invokes `ring_retire_shared` and then polls with interrupts masked; B splits shared into Q and T. `chain_quiesce` stops issuing and drains pending PI before output. Token/generation publication across those callbacks, B phase mapping, final readers and poll correlation remain unwired. Eligible observations can recur after a refused start and are not necessarily the instant a resource first became eligible.

The present parser assumes all phase records come from main while callbacks also run in IRQ; its exact-five-event model and 256 IRQ capacity are not yet justified by actual callbacks. The producer now permits phase events in either single-writer partition; `chain_bridge.h` maps the recovered chain sites using absolute load id rather than the currently executing token, and a host test drives both A and B chains through poll and IRQ. The bridge is injected into four experimental compiled ROMs; no capture or physical validation has been performed. The 256-record IRQ capacity still lacks a worst-case proof. Per-writer CP0 deltas smaller than half a wrap detect local ambiguity but do not establish cross-partition ordering or exclude undetected whole wraps. No linked headroom or physical highwater has been measured.

The current existing ring probe cannot just be enabled: builder capture selects
positions 126–127, while measured indices 16–19 and 112–115 correspond to
positions 143–146 and 239–242. `edge_capture.h:g3_edge_event` filters out
`W7_EDGE_QKV_COMPLETE`, `W7_EDGE_TAIL_ISSUE`, and
`W7_RING_QKV_RETIRED`; it also has no PI/SP/IRQ status sampling. Event ids 83–86
are already reserved for boundaries/refusals, so extending the encoding must
avoid collisions. `--g3-edge-ring-probe` excludes `--g3-edge-token-events`.
The latter allocates 128*(480+80)*8 = 573440 bytes in records alone; this
exceeds the selected physical margin of 92100 bytes. The existing separate
main/IRQ writers (`edge_ring.h`) and overflow accounting should be reused,
with eight selected token slots and a proven capacity including metadata,
alignment, linked image and stack/heap highwater. Do not assume this fits.

A successful follow-up must define unambiguous Q/T/E eligibility, issue,
completion, final-reader and release-poll boundaries (including A's unsplit
shared transfer), per-producer ordering/overflow and CP0 wrap handling. Pin
build inputs/flags, toolchain, ROM hashes and an embedded build ID emitted in
telemetry, with equal-allocation null/stamp arms and explicit strict opt-in.
Parser must reject missing guards, losses, duplicates, misordering, alignment
and build-ID mismatches; verify 128 outputs, 255 guard checks, zero errors,
FIFO, lease, max-one-PI and measured highwater <= 8357228. Compare null vs
stamp overhead; interval wall time is not exclusive device service. Do not
attribute R4300 cache stalls or RDRAM arbitration to nonexistent counters.
Reject new schedules absent a legally movable late wait or robust mean and
last32 improvement, or on any invariant failure. Lead review precedes capture.

Evidence inputs: `research/RESEARCH_AUDIT.md` sha256
`e40fc575a76b5b257c7fccb05ebf1e16558faa256fef4d6687e84ffb4fd5c1d0`;
private `CONTEXT_REPLAY_128.json` sha256
`3b148d97eb76d36056ac57225708f7b585838597d4c0f21c3d88a654efcb3480`.
Replay chronology is modeled, not physical per-load evidence.
