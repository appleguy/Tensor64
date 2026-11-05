# PAD_MASK_v1 — exclude padding from MoE dispatch/capacity/loss/drop (SCO-825)

Date: 2026-11-05. Host: Mac Pro, CPU only (python 3.11.18, torch 2.1.1, 4 threads).
Fixes SCO-635 **trap 2** (padding tokens counted in MoE dispatch, capacity, aux/balance
loss and the drop metric) ahead of the r128/r192 CE run. Implementation lives in
`experiments/t64_quality/t64cs_hybrid.py`; new test
`experiments/t64_quality/test_t64cs_pad_mask_v1.py`.

## What changed (file:line)

All changes gated behind `T64CSCfg.mask_padding_in_routing: bool = False`
(`t64cs_hybrid.py:131`, comment 128–130). Flag off = legacy path, byte-identical
forward and unchanged call signatures.

| Location | Change |
|---|---|
| `t64cs_hybrid.py:131` | New cfg flag `mask_padding_in_routing`, default `False`. |
| `t64cs_hybrid.py:589–611` (`_forward_impl`) | `valid = input_ids.reshape(n) != 1` computed only when flag on (line 606); `n_route = int(valid.sum())` else `n` (607); `extra = {"valid": valid} if valid is not None else {}` (610) so flag-off call sites pass no new kwarg; training capacity uses `n_route` (611). |
| `t64cs_hybrid.py:261–334` (`StreamedExpertPool.forward`) | New trailing `valid: Optional[torch.Tensor] = None` (268). Masked dispatch: `pos` computed via `F.one_hot(flat_e, e) * flat_valid.unsqueeze(1)` cumsum so pads take **no slot at all** (282–288); `keep = keep & flat_valid` in both static (294–295) and dynamic (303–304) modes; drop metric counts only valid assignments (333–334). |
| `t64cs_hybrid.py:503–524` (`_route`) | New trailing `valid` kwarg; ptop (509–512) and frac/balance/z (517–524) restricted to valid rows when masked. |

No new mask parameter on `forward`: the mask is derived from `input_ids` inside the
forward pass using the existing pad convention `<|pad|>` = token id 1.

## Before / after (n=192, f=2.0, ⅓ valid / ⅔ PAD, seeds 0–4)

| Quantity | Flag off (legacy) | Flag on |
|---|---|---|
| drop mean | **0.565833** (SCO-635 anchor 0.5658 ±0.005 ✓) | **0.277187** |
| capacity (train) | 39 (= f·n·k/E) | 13 (= f·n_valid·k/E) |
| pad dispatch | pads dispatched & dropped | zero pad dispatch (keep & valid) |
| aux/balance/z/ptop | includes pad rows | valid rows only |

Flag-on drop rates, seeds 0–4 mean (f=2.0, ⅓ valid):

| n | valid | flag off | flag on |
|---|---|---|---|
| 64 | 22 | 0.547188 | **0.244545** |
| 192 | 64 | 0.565833 | **0.277187** |
| 1024 | 342 | 0.569570 | **0.274620** |

Flag-on n=192 (0.277187) equals the SCO-635 masked-counterfactual mean 0.2771875
from `probe_results_v1.json` (cross-check in `pad_mask_v1_evidence.json`, diff
<1e-6; n=64 cross-check 0.24454545 vs 0.24454545 likewise).

## Acceptance evidence (HOST, deterministic)

- `test_t64cs_hybrid.py`: **Ran 9 tests in 0.484s — OK** (unchanged).
- `test_router_capacity_probe_v1.py`: **TOTAL 0.55s (6 tests, 0 failed)** — includes the
  fixed-signature `RouteCapture` telemetry test, confirming flag-off signature compat.
- `test_t64cs_pad_mask_v1.py`: **Ran 9 tests in 0.827s — OK** (flag-off anchor
  0.5658±0.005, zeroed exact, reconciliation, all-valid bitwise).
- Zeroed-router discriminator (64 valid of 192): flag on f=2.0 → C=13 → 51/64 =
  **0.796875 exact**; f=1.0 → C=7 → 57/64 = **0.890625 exact**; flag off f=1.0 →
  172/192 ≈ 0.895833 (parity: true).
- Flag-on reconciliation: per-call mean 0.3375 vs `last_stats.expert_drop_frac`
  0.3375000059604645, abs diff 5.96e-09 < 1e-6.
- All-valid batch (no PAD): flag on/off bitwise identical — logits, h_final,
  head_weights and `last_stats` all exactly equal.
- Evidence: `/Volumes/NVM/Tensor64-Private/working/overnight-sco574-qwen/SCO-825/`
  (create-only), git head at run `c49364bd`.

## What this does and does not fix

- Fixes trap 2: padding no longer consumes expert capacity, no longer inflates the
  drop metric, and no longer distorts aux/balance/z/ptop.
- **Trap 1 is still open**: routing remains concentrated under
  `moe_route_source="prev_token_early"` (top expert mass / low balance are a property
  of the routing source and expert count, not of padding). Nothing here changes which
  expert a valid token goes to; balance values above (≈1.10–1.21) are valid-row-only
  but the concentration itself is unchanged.
- Eval branch: `capacity = n` in `self.eval()` is **unchanged** by design — eval
  capacity already bounds all positions; only training capacity switched to the valid
  count.
- Valid-only rank semantics: with masking, first-come rank counts valid assignments
  only, so the same valid token set dispatches identically regardless of how many pad
  slots surround it (pads take no slot). With an all-valid input this reduces
  exactly to the legacy `_expert_positions` rank (verified bitwise).
- Degenerate all-pad batch, flag on: `n_route = 0` → `capacity = max(1, …) = 1`,
  aux stats mean over empty sets → NaN. Accepted and documented; training runs are
  not expected to emit all-pad batches, and flag off is unaffected.
- Bool-mask caveat: `valid` must be a **bool** tensor. An int64 mask silently breaks
  the metric (`keep & int` promotes to int64, then `keep[flat_valid]` becomes an
  index-gather, not a boolean mask). The model only ever passes `input_ids != 1`
  (bool); the pool docstring states bool.
- Kwarg compat: flag-off forwards pass no extra kwarg, so monkeypatch wrappers with
  fixed call signatures (e.g. `RouteCapture` in `test_router_capacity_probe_v1.py`)
  keep working — verified by that suite passing unchanged.

## SHA-256 of cited outputs

| File (under `/Volumes/NVM/Tensor64-Private/working/overnight-sco574-qwen/SCO-825/`) | SHA-256 |
|---|---|
| `pad_mask_v1_evidence.py` | `719e5009c578d13f0ccc0e7bdced516a7233d78eb2ded649af2a7706a6b7eb9d` |
| `pad_mask_v1_evidence.json` | `08d3073c8774b910403565915ff492fef005b9363c149857c24a4151388d536e` |
| `test_t64cs_hybrid.log` | `afe16afcfe922ced15ea6fa2bd87931ba9d4bb4b12b3fa62fb898846067b59cd` |
| `test_router_capacity_probe_v1.log` | `393d2524c2f187f18eef38b3fdf54905e0562f62e0c29bb15ea16d65572e8c1a` |
| `test_t64cs_pad_mask_v1.log` | `348cbfe4531b40a52e0aef24fa3541d48aad403781ecf46c4f58d4aa622b2571` |
