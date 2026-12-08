# Pebble exact-fit pack recipe and per-layer digit planes

How to make `w6g64_til04_ef.t64p` from the TIL04 pack, build the ROM with it,
and test the per-layer mixed activation digits (s3y10).

## 1. Make the exact-fit pack

Input (mac.local):

    /Volumes/NVM/Tensor64-Private/working/pebble25-pack/w6g64_til04.t64p
    20,039,808 B, sha256 c5605c596bb29afc1c1d3e39e3dd44dbe61cfd71f747d7ba7b34325f36031594

Command, from the repo root (or anywhere; the script takes paths):

    python3 scripts/pebble_exact_fit_pack.py \
        --src  w6g64_til04.t64p \
        --out  w6g64_til04_ef.t64p

Output:

    19,366,656 B, sha256 eb3dcadf1ae7bbc5069c49d675323045a50da186a0b55d1cc36b476f734bc092
    header flags 54 (TIL04 bit 4 + exact-fit bit 5 + existing bits)
    68 tensors, group 64

The script rewrites only each 608-column tensor's padded tail group: the 400-B
T64TIL04 record (384 B of six-bit planes + 16 B FP16 scales) becomes a 208-B
record (24 byte planes + 16 B scales) and header flag bit 5 is set. Every other
byte is copied unchanged; `code_off`/`scale_off`/`f32_off` are rewritten because
the payload shrinks. `--json` prints the per-record accounting; the tool fails
if a source record is not the expected 400-B tail group.

The demo Makefile selects the pack by layout flags, not by path:

    PEBBLE_RSP=1 PEBBLE_TIL04=1 PEBBLE_EXACT_FIT=1   -> w6g64_til04_ef.t64p
    PEBBLE_RSP=1 PEBBLE_TIL04=1 PEBBLE_EXACT_FIT=0   -> w6g64_til04.t64p
    PEBBLE_RSP=1 PEBBLE_TIL04=0                      -> w6g64_til03.t64p

Search order for that filename: `PEBBLE_PACK_DIR`, then
`benchmarks/n64/pebble25_demo/packs`, `$(SOURCE_DIR)/packs`,
`$(PROJECT_ROOT)/packs`, and finally the Mac-Pro share
`/Volumes/NVM/Tensor64-Private/working/pebble25-pack`. Set `PEBBLE_PACK=<path>`
to override. The build copies the chosen file to `obj/fsroot/pack.t64p`; check
that copy's sha, not just the source.

## 2. Build the ROM (s3y9 recipe, unchanged)

Clean the derived inputs before every build (stale fsroot pack/DFS bug):

    rm -f obj/fsroot/pack.t64p obj/fsroot/prompts.bin obj/fsroot/vocab.bin \
          obj/pebble25_demo.dfs
    rm -rf obj/v3

    N64_INST=$HOME/.local/share/n64-toolchain \
    PEBBLE_GEN=32 PEBBLE_SAMPLING=1 PEBBLE_BUDGET_SECONDS=1800 \
    PEBBLE_RSP_SCAN=3 PEBBLE_TIMELINE=1 PEBBLE_EXACT_FIT=1 \
    ROM_BUILD_ID=ef-s3y9 make

Expected `obj/fsroot/pack.t64p` sha `eb3dcadf…`, `prompts.bin` sha
`7047b2ec…` (444 B), `vocab.bin` sha `b9d2f59e…`. The ROM embeds the pack
(T64PBL01 magic at ~423,440, flags 54, 68 tensors). `PEBBLE_D2` defaults to 0,
so this is the bit-identical s3y9 build.

## 3. Per-layer mixed activation digits (PEBBLE_D2)

`PEBBLE_D2=1` runs the wide GEMV on two activation planes for the tensors whose
bit is set in `PEBBLE_D2_MASK` (a 21-bit name mask, not a pack index):

    sum (u-32)*x  ~=  (h*8192 + m*64) / 32^2 / scale

The low plane is dropped (N = h*8192 + m*64, rounded to 64) and the RSP skips
the final activation pass for that tensor. The CPU pack layout, output ABI and
recombine are unchanged.

Slot order (`pb3_d2_names`): blk0..blk7 in_proj/out_proj, blk3/7 fc1/fc2/wqkv/wo,
and `wte` (tied lm_head), 21 entries.

Host search (one binary, mask per run):

    cd benchmarks/n64/pebble25_demo
    make -f Makefile.host PEBBLE_D2=1 BUILD_DIR=obj_host   # or the host target used before
    PB_D2_MASK=<hex> ./pebble_host_demo_rsp <ef pack> \
        obj/assets/prompts.bin obj/assets/vocab.bin

Compare each run's `T64BENCH,PEBBLE_TOKEN,prompt=N,step=N,in=N,out=N` lines to
the 160-line reference `cpu.ids`.

**The host oracle is not the RSP.** `pb3_ref` reconstructs N and multiplies
centred codes in exact integer arithmetic; it deliberately does not model the
RSP wide-kernel MAC/limb path. On three-digit activations the low plane hides
the difference, but with D2 the sampler can see it. On 2026-12-07 the physical
console and ares both scored the host-searched mask `0x1FFFFD` at 134/160
(first divergence prompt 4 step 6, out=469 vs ref 280) while the host scored
160/160. The host also errs the other way on other masks (`0x1FFDFD`: host 154,
ares 103). Gate D2 masks on the console or on ares (below), not the host alone;
keep the host run as a second opinion only.

Ares gate (reproduces the console bit-for-bit on the tested ROM; same pack,
prompts and vocab as the handoff ROM):

    ~/T64-build/ares-t64/desktop-ui/ares.app/Contents/MacOS/ares \
        --system "Nintendo 64" --no-file-prompt <emu-log ROM> > ares.log

Build the gated ROM with `PEBBLE_EMU_LOG=1` (extra ISViewer log channel only;
numerics unchanged) and compare its 160 `PEBBLE_TOKEN` lines to `cpu.ids`.

Result: the full single-drop sweep around `0x1FFFFD` left only three 19-tensor
masks passing ares (drop slot 2, 3 or 7) and all three fail the host
(133/158/156). The final mask is `PEBBLE_D2_MASK=0x17F7FD`: 18 of 21 tensors
two-digit, the three-digit ones are slot 1 (`blocks.0.mixer.out_proj`), slot 11
(`blocks.4.mixer.out_proj`) and slot 19 (`blocks.7.wo`). It is 160/160 in
**both** ares and the host. Bake it into the guest build:

    ... PEBBLE_EXACT_FIT=1 PEBBLE_D2=1 PEBBLE_D2_MASK=0x17F7FD \
        ROM_BUILD_ID=s3y10-d2c make

ROM: `~/T64-build/scan32-v4/benchmarks/n64/pebble25_demo/pebble25_demo.z64`,
sha256 `b2566c240cf37a00a0fb7304cb9213243c13aa15da96be4124a2ed4332e46ba5`,
19,824,640 B (embedded id `s3y10-d2c` at 281,192; pack at 426,080).
RSP overlay: text 0xCC0 B in IMEM, data 0x420 B in DMEM (the two-digit
commands reuse the s3y9 bodies, test the command id, and copy the FP16 scales
on pass 1 because pass 2 is the pass that normally writes them). Host gate on
the same tree: 160/160, 15.744 ms/token. With `PEBBLE_D2=0` the build is the
s3y9 ROM above.

## 4. Run-context KV and the ring it buys (`PEBBLE_CTX_FIT`, s3y10-d3)

The token is PI-bound: 19,130,656 B/token at the stock-gateware optimum
19.46 MB/s is a 982.9 ms floor, and d2c measured 1003.6 ms, so only ~21 ms of
stall is exposed. Bytes cannot shrink (every weight is read exactly once and
all 21 int6 tensors use all 64 codes) and the PI rate cannot rise without new
gateware (`2026-10-24_fast_pi_headroom_v1.md`). What is left is the read-ahead
ring, and the ring is limited by heap the model takes before it.

On the console d2c log, `phase=model` holds 5,634,280 B: `ssm_state`
3,735,552 B plus attention KV 1,245,184 B at `ctx=128`, leaving 1,915,384 B for
the ring. The three `s_grp` fallback staging buffers are *not* part of that
(the console `avail` already excludes nothing: `pb3_grp()` allocates lazily and
the ring never misses), so the KV is the only sizeable block that is bigger
than the demo needs.

The demo's five prompts are 15-17 ids and it generates 32 tokens, so the
longest sequence is 49. `PEBBLE_CTX_FIT=1` (default 0) computes
`ctx = max_prompt + PEBBLE_GEN + 1` after the prompts are parsed and passes it
to `pb_model_init`. Attention only bounds the position with `len >= ctx`
(`pebble_ops.c`), so a shorter cache is numerically identical for every
sequence that fits:

- KV 1,245,184 -> 486,400 B; `heap_avail` 1,915,384 -> 2,674,168 B.
- Ring 14 -> 19 groups (2,576,400 B). Calibrated stall `-67.10 + 2247.95/N`
  predicts 93.5 -> 51.2 ms; the wall band is 965-985 ms from 1003.6.
- `heap_avail()`'s host mirror adds the same KV delta so the host ring depth
  tracks the console; the ROM logs `PEBBLE_CTX,fit=1,ctx=…` and `ctx=` in
  `PEBBLE_START` as proof.

Build (same recipe as section 2 plus the two flags):

    ... PEBBLE_EXACT_FIT=1 PEBBLE_D2=1 PEBBLE_D2_MASK=0x17F7FD \
        PEBBLE_CTX_FIT=1 ROM_BUILD_ID=s3y10-d3 make

ROM: `~/T64-build/scan32-v4/benchmarks/n64/pebble25_demo/pebble25_demo.z64`,
sha256 `f312a13984865fc4b14a31f7bc86b8452e92c94a3316f63d60398367150df31b`,
19,824,640 B (build id at 281,352, pack at 426,352). Host gate 160/160 and
ares gate 160/160 (EMU twin with `PEBBLE_EMU_LOG=1`, same pack/prompts/vocab).

**Host id gates must pass `PEBBLE_SAMPLING=1`.** `Makefile.host` grew the flag
because it never forwarded `PEBBLE_SAMPLING`: its id gates were comparing a
greedy host decode against a `sampling=1` reference and silently scored 0/160
on this pack. Same flags as the guest build, or the tokens are not comparable.
