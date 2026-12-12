# From R1 checkpoint to cartridge panels

From the repository root after producing a canonical R1 export, use a new directory.

```sh
python -m trainer_core.l1.image model.t64 out/rsp --layout r1-luv-v2 --limit 72
python -m trainer_core.l1.image model.t64 out/rsp --verify-only
```

The command writes a payload and a raw 512 MiB SD table. It checks the two binary digests, reconstructs addresses from the ordered tensor directory, and reverses every transformation against the input. The output needs a guest program, its static offsets and the correct PI mapping before it can boot. Keep the index with the source identity. The image reader verifies internal consistency. Use verification against an independently pinned export when the provenance matters.

`r1-panel-v1` (legacy API default) keeps planes split. `r1-luv-v2` (CLI default) uses BE magic `T64R1PI2`, version 2. One 1,032-byte record covers 32 output rows by 64 columns, ordered by output stripe then input group. Each of the four 256-byte tiles contains 32 consecutive input pairs, with eight output lanes per pair and the even column in the low nibble. The final eight bytes are four unsigned BE halfword multipliers, each the canonical Q15 scale shifted left by its plane exponent. Read them directly. Retain the exponent directory to reverse the transform. No physical panel grows.

With limit 72 a 512 by 512 projection splits into 72 and 56 records. Resident Q, K and V are consecutive in projection order and total 256 records. They can be dispatched together with one transformed 512-element input when all three are present. A partly streamed QKV requires readiness and new dispatch accounting. Never cross an attention visit. The two expert projections consume different refinement inputs, so this optimization cannot be applied to their gate and up weights.

The independent console fixture generator is at `benchmarks/n64/l1_w4_probe/generate.py`. At the 2B snapshot the concatenated first core QKV bytes have SHA-256 `6e3325a1d8e49dc575b2c6132c34f29f307f791ba8b24480d090a6a299fc71e1` in both implementations. The V4 probe tests a 512-column RSP path. This does not qualify all 987 physical panels, the shorter adapters or the 1,152-column down projection on hardware.

