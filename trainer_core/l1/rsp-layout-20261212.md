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


## Header-bound two-column correction

The optional `r1-luv-v3` layout uses magic `T64R1PI3`. It requires a Q6
two-column signed-byte downward-projection residual and the exact SHA-256
of its base pack. The layout leaves every v2 matrix address and the 2,048-byte
PI header length unchanged. All multibyte fields use big endian order.

| Interval, end exclusive | Contents |
| --- | --- |
| [0, 64) | Magic, version, geometry and Engram SHA-256 |
| [64, 96) | Base pack SHA-256 |
| [96, 128) | Correction SHA-256 |
| [128, 630) | 502 plane exponents on R1 |
| [630, 640) | Zero fill |
| [640, 1680) | 16-byte C2Q6 record header and 512 signed byte pairs |
| [1680, 2048) | Zero fill |

```sh
python -m trainer_core.l1.image model.t64 out/rsp-v3 --layout r1-luv-v3 \
  --patch correction.bin --patch-sha256 "$PATCH_SHA" --pack-sha256 "$PACK_SHA"
```

Repeat with `--verify-only` on the same directory to check every reconstructed
tensor and the patch identity. Obtain both hashes from the same trusted fit
receipt. Matching the submitted hashes cannot prove this fit was beneficial.
A v3 image activates its correction in `Decoder`, rejects an inconsistent
override and requires the packed W4 and Q6 path. Check both input scales and
apply the delta after the W4 sum with a single joint round. For a resident
copy, budget 1,040 aligned RDRAM bytes and a startup read if the header
is not already present. Physical panel prefixes cover the unchanged W4
stream only. Verify the correction separately before use. A v3 data image
has no boot code or device loader.
