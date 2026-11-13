# Telemetry integration gate — not capture-ready

The locked source/ROM fixtures cannot be read: canonical `build-off` and
`build-on` are self-referential symlinks. Verify without hardware:

```
python3 codesign/binding_chain_750/lever9/telemetry/check_fixtures.py --root /Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/binding_chain_750/lever9
```

Restore the exact private A/B fixtures at another absolute root, then pass that
root to the same command. `BUILD_LOCK.json` pins all five generated source
files and both ROMs; reject any mismatch, missing file or symlink loop. Do not
retarget or overwrite the canonical links. Without the actual compiled source
and ROM, source-level compatibility and matching baseline ROMs cannot be
established; no A/B probe ROM hashes or physical commands are claimed here.

Existing interfaces make a *staged-only* integration plausible, not yet
proven. `build_optin.py:staged_write` already patches generated `main.c`,
`x5v6_chain.h`, `x5v6_ring_sched.h`, `e2e_core.c`, and `e2e_core.h` before
compilation. A telemetry-only wrapper could chain this interception and patch
generated `g3_edge_capture.h`, but must prove write ordering and fail closed on
all source drift, both schedule arms and both instrumentation arms. Do not edit
shared production sources without reporting the exact required change first.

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
