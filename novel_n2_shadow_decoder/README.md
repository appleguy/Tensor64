# Candidate shadow-decoder trace

**HOST / ANALYTIC / UNCLEAN. No N64 timings. No generation-quality claim.**

Run from `/Volumes/NVM/Paperclip/workspaces/tensor64`:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 novel_n2_shadow_decoder/shadow_decoder.py
```

The standard-library-only replay writes within this directory. It evaluates
M=1/2/4/8 at context 128/256, fixed externally supplied routes and causal synthetic
routes, with all-accept, zero-accept and middle-reject fixtures. M includes the
anchor position and the final correction/bonus prediction, hence M-1 draft IDs.
M=1 has no proposal to reject. `--one` is a narrow smoke. `--output` must stay
inside the owned directory. There is no device, GPU, emulator or network code in
the decoder. `pin_sources.py` separately snapshots local input metadata.

`results/graph_*.json` contains every top-level event, logical buffer version,
producer, reader, size/alignment, arena address and release/completion fences.
Addresses are fixture arena offsets, never linked physical addresses. Each matrix
node carries an executable nested tile-loop description with exact loop counts,
SP traffic and DMEM offsets. `pi_segments()` enumerates bounded segments without
64 KiB crossings after a symbolic asset-local offset is supplied. N6 must bind
the absolute source before those splits are deployment-valid.

Weight views are deliberately **materialized copies** in this fixture: their full
RDRAM reads/writes and allocations are charged. They are not free aliases. Expert
banks use one fixed staging region, so each distinct expert is loaded again at
each layer loop. Both core layers stay through a group's two loops. Head A and
64 blocks of 256 vocabulary rows are streamed; every block scans every position.
There is no certified pruning, cross-loop expert retention or overlap credit.
CPU waits conservatively across matrix work; this is an executable baseline
order, not an optimized production pipeline.

The CRC machine uses 32-byte patterns repeated to each declared buffer length.
The CRC covers **all logical bytes**, including tails, without materializing a
trained tensor. Immutable assets preserve the same pattern across reloads;
views perform real byte slices and matrix fixture lanes are independent. The
oracle uses immutable producer versions; execution uses a finite aliasable arena.
Every read and stored expected CRC is checked. Partial-order ancestry checks
ownership release before reuse, even when construction order happens to serialize
two events. Injected overwrite, unavailable-route, future-KV and corrupted-byte
fixtures must fail. This proves this byte-machine implementation only: its
hash-based operators and recurrence tokens do not implement attention, softmax,
Q6 arithmetic, routing gates, Engram mathematics or trained head argmax.

Speculative KV uses private per-layer deltas and never overwrites committed KV
during verification. Repair discards the rejected suffix; commit retains the
accepted inputs plus the correction/bonus-predicting input. The correction or
bonus token remains the **pending next input**, so no eager repair forward is
silently omitted. This ownership fixture does not certify the real state ABI or
state equality after rollback; N4 must supply that proof.

Every duration is `UNPRICED`. `wall_model()` fails closed with null ticks/seconds
until all durations are supplied; its optional unitless structural test computes
dependency-constrained finish times and interval unions. Resource busy sums are
never added across resources. Conditional bytes/11.7 MB/s fields are sensitivities
outside the candidate's measured domain; they are not speed predictions or valid
lower bounds. Fixture committed outputs are distinct from actual committed text,
whose count is null. See `report.md`, `unpriced_ledger.json`, and
`implementation_packet.md` for evidence limits and the exact handoff.
