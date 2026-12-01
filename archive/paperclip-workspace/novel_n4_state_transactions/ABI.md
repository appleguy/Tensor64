# N4 state and transaction ABI v1 — HOST, synthetic, UNCLEAN

Frozen before the first differential run. This is a CPU state contract, not a
packed N64 numerical ABI. N1's `novel_n1_packed_abi/` was absent at initial
inspection (2026-10-29 09:23Z). No packed operation is silently substituted.
N1's `contract.json` became available and was read at 09:30Z. Its exact sentinel,
prime-adjusted Engram hashes, loop-zero KV ownership, per-layer route reuse and
first-maximum tie convention are reused here and its SHA-256 is pinned. N1
explicitly leaves the full-student cache-state deployment ABI missing. Its
FP32 same-shape bit-equality control is consistent with this transaction oracle;
the full-prefix check below is a separate, nonexact diagnostic with different
kernel shapes, not an N1 promotion pass.

The implementation imports canonical T64CSHybrid modules read-only. It traverses
the actual group/loop/physical-layer graph over a block of candidate positions.
Reference row kernels intentionally use the same one-row FP32 operations in the
block and serial paths. This makes byte-exact state comparison meaningful without
claiming a fast batched GEMM implementation. No autocast, QAT, GPU or checkpoint.

* Transaction-versus-serial state and logits: **byte exact**; greedy IDs/routes,
  cache tags, token histories, epochs, EOS and physical ring slots: **exact**.
* Canonical full-prefix numerical check, before eviction only: FP32
  `atol=2e-5, rtol=2e-5`, routes and greedy IDs exact. These tolerances are frozen
  for differing GEMM/SDPA shapes; they do not excuse a transaction mismatch.
* K/V is FP32, post-RoPE K and unrotated V. Position is absolute and never rebased
  on eviction. Cache includes the current position and at most its preceding 255
  positions. The old contextualized K/V is retained; cropped-prefix recomputation
  is a different model. Physical ring slot = absolute position modulo 256.
* `kv_share_loops=true`: one K/V ring per `(group, physical_layer)`, written at
  loop zero only. Otherwise one per `(group, loop, physical_layer)`. The owner is
  never just the physical-layer number across groups.
* `prev_token_early`: carry the normalized output of global step zero's resident
  attention + shared FFN, before routed experts/Engram. Within a candidate block,
  shift these vectors; row zero uses the committed carry or learned default.
  `early_layer` and `current` are also implemented. Final-hidden `prev_token`
  Jacobi inference is explicitly unsupported by this parallel adapter.
* Per-layer route reuse is token-local across loops. Last routes/gates are
  observable state; there is no persistent reuse of a previous token's route.
* Engram v2 reads the two preceding token IDs, independent of KV eviction, with
  sentinel at document start. Real canonical hash/gate/projection operators are
  called. Synthetic nonzero V projection prevents the initialized identity from
  hiding a history bug. Tables/weights are immutable during inference. Training
  touched-table telemetry is excluded; stats collection is disabled.
* Expert weights remain canonical immutable CPU tensors. A synchronous logical
  two-slot LRU per physical block tracks `(expert id, content fingerprint)` in
  token then step order. It tests ownership metadata, not physical DMA/cache
  coherence or streaming latency. No in-flight reader or DMA crosses a boundary.
* Both target and draft maintain complete independent decoder state. Forced
  synthetic proposals exercise rejection; this is not acceptance/quality evidence.
  Last logits are committed state; all candidate logits, proposal IDs and deltas
  are transaction-owned and dropped at close. No RNG or sampler state exists:
  greedy argmax chooses the first maximum, and fixture proposals are deterministic.

`begin(ids)` snapshots both committed states and verifies all candidate positions
in a block. No committed tensor may change. `accept_prefix(k)` reconstructs both
states from the snapshot plus only the first k deltas, retaining overwritten
pre-transaction slots when k < M. It checks every accepted ID against the greedy
distribution immediately before it. A first rejection permits `repair()` with
exactly that target greedy ID. `commit()` atomically publishes both states and
releases all speculative buffers. All-accept commits M positions without a bonus
token. `abort()` discards every speculative effect and restores no data because
the live states were never mutated. Repeated abort/retry must be idempotent.

EOS is a caller-specified token ID: acceptance ends at the first accepted EOS;
repair can itself be EOS. No subsequent feed is allowed until document reset.
`reset()` is legal only without a live transaction, increments document epoch,
zeros every ring and restores both sentinels/default route sources. Absolute
position resets to zero only at document reset.

Byte accounting reports tensor payload plus a declared compact metadata encoding,
not Python object overhead, allocator/RSS peak or N64 time. Snapshot and delta
copies, bytes copied and peak persistent transaction payload are recorded.
Candidate work/scratch and immutable model weights are separate. ANALYTIC Arch-A
projections state storage assumptions explicitly. No positive spare live memory is
proven in the supplied strict ledger; an exact HOST fixture cannot certify fit.

Residuals: synthetic weights/IDs, no trained-model or quality evidence, FP32 host
reference rather than packed Q6/INT8 runtime, reduced synthetic table dimensions,
no physical cache/DMA, no whole-model fit, no N64 speed, no clean-data claim.
