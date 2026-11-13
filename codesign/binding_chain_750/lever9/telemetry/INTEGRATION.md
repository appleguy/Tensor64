# Telemetry integration gate — not capture-ready

Recovery verified all five compiled source hashes for each arm and the original A ROM. The historical B ROM is unavailable; this does not block fresh builds. `BUILD_LOCK.json` remains the strict historical lock. Do not retarget canonical selflinks. The retained A source archive is read-only; B source compatibility was verified by applying the schedule transformation.

`build_experimental.py` now injects the chain hook and bounded producer into the staged builder for either schedule; `stage_runtime.py` samples CP0 and PI/SP/MI status in the actual main/IRQ context and emits experimental big-endian wire records after chain quiescence. This is not capture-ready: retirement and immediate release-poll observations are wired; separate IRQ boundaries, authenticated framing and chronology anchors remain unwired; the emitted build identity is experimental and is not sufficient to authenticate ROM content; four experimental ROMs compiled and linked, but none is capture-ready or physically verified. The older JSON validator is a proposed contract, not a parser of ROM output.

Actual ownership: chain events run either inside `p5_pi_isr` or in main under interrupt masking; `x5t_in_isr` denotes the former. `w7_chain_issue` advances `next_load` only on successful start; completion uses `pending_k`, and one logical load comprises sequential shared and expert transfers in A. Main's shared retirement invokes `ring_retire_shared` and then polls with interrupts masked; B splits shared into Q and T. `chain_quiesce` stops issuing and drains pending PI before output. Absolute load ids identify generation across callbacks; retirement and poll observations cover the A shared/expert and B Q/T/expert release sites, but their semantics and completeness require validation. Eligible observations can recur after a refused start and are not necessarily the instant a resource first became eligible.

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

Latest experimental staging emits a non-circular input-derived ID and receipts bind it to the compiled ROM hash; it does not yet bind all assets/toolchain into a collision-resistant identity. `experimental_log.decode` can check the emitted ID against the expected receipt. Final-reader observations use the actual `W7_RING_*_RETIRED` callback and release-poll observations are placed immediately before the corresponding existing locked poll. They remain observational, and the old JSON validator is not suitable for them.

An earlier pair of B null and stamp builds compiled but the existing `scripts/check_icache_alias.py` gate rejected `attention:lrintf` (`attention=0x80024000`, `lrintf=0x80000870`, seven shared I-cache lines). Do not bypass the guard or use those ROMs. The subsequent common 9216-byte opt-in text pad passes the existing guard for all four new builds; those builds remain experimental and are not capture-ready. A null and stamp builds passed that gate; none of these is capture-ready. Sparse-interval epoch proof, IRQ boundaries, worst-case capacities and memory highwater remain unresolved.

Four common-flag builds and logs are retained under `/Volumes/NVM/Tensor64-Private/working/t64-ring-telemetry-pass3-lanes-305/pass5-{A,B}-{null,stamp}`. `verify_build.py` checks their recorded source/header/ROM hashes, embedded IDs, manifest binding and I-cache results. It does not authenticate the complete inputs or prove timing. `project_memory.py` compares linked `__bss_end` against locked historical A and adds the B ring delta: projected A 7634640, B 8320192 bytes, B margin 37036 below 8357228. These exceed the strict 7597480 tier by opt-in, are projections rather than dynamic upper bounds, and are not measurements for these ROMs.

Native host replay for both schedules returned 128 rows matching the pinned expected T75 IDs and CRCs byte-for-byte; this is not validation of IRQ, ring timing, physical guards or console execution. No physical capture was attempted.

Chronology still fails closed: the present 32-bit CP0 record cannot reveal an entire unobserved wrap. The installed libdragon `get_ticks` implementation extends CP0 by updating its accumulator when called; without a demonstrated maximum sampling gap below a wrap, it cannot alone prove that no wraps were missed. A bounded periodic epoch source or an independently enforced sampling-gap bound is needed before accepting sparse early/late ordering.
