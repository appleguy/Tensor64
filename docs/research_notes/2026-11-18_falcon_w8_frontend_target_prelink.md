# Falcon W8 UTF-8 frontend: VR4300 prelink audit (b-5fbif.20)

The host differential receipt does not exercise the VR4300 compiler or bound
the runtime prompt encoder's memory. This audit is **offline object compilation
only**; no ROM was linked or run, and no held lane or device was touched.

At frontend source `e51432ed2` / smoke fix `6600a94ba`, the installed
mips64-elf GCC 16.2.0 with the libdragon target and warning settings
(`-DN64 -march=vr4300 -mtune=vr4300 -mabi=o64 -std=gnu17 -O2 -Wall -Werror`)
rejects `falcon_w8_text.c`: GCC cannot prove that a successful
`literal_at` initializes `len` and `id` on the caller's path. This is a
target build blocker, not an observed uninitialized read. Initializing them
to `0` and `-1`, respectively, in a scratch copy passes the strict compile.
The tracked frontend was not changed in this audit.

With the scratch fix, GCC `-fstack-usage` reports:

| Path or frame | Bytes |
|---|---:|
| `fw8_text_encode` | 18,520 |
| `fw8_text_segment` | 7,352 |
| `punct` / `split` / `digits` | 80 / 80 / 0 |
| `fw8_bpe_segment` | 2,168 |
| `visitor_cart_byte_id` / `visitor_cart_pair` | 48 / 56 |

The reported frames on the nested segment path sum to **26,032 B**
(includes `punct` and `split`); on encode → BPE → pair to **20,744 B**.
The paths are separate, not additive. Neither sum includes ancestors,
out-of-line libc, I/O callbacks or interrupts. The segment sum consumes
about 40% of the corrected W8 baseline's nominal 64 KiB top-of-RDRAM
stack reservation; it cannot be admitted using the old 16 KiB abstract
stack entry. It does not prove the final high-water mark.

Object `falcon_w8_text.o` already includes 44,778 B of read-only classifier
ranges, literal records and strings (31,116 + 6,288 + 7,374), separate from
the 1.5 MB cart BPE asset. The literal records include relocatable references.
Account for their linked sections, padding and startup residency rather than
calling all tokenizer overhead cart-only. Do not treat the sum of object sizes
as the ELF span.

## Strict compile fixed; integration still open

The minimal initialization change is now tracked with the frontend. All four
target objects pass the strict command below without relaxing any warning.
A VR4300 relocatable prelink resolves the internal encoder, segmenter, cart
reader and BPE symbols; only libc `memcmp`, `memcpy`, `memmove` and `memset` remain
undefined. Reported stack frames are unchanged. The prelink omits the runtime
caller, PI callbacks, ROM layout and interrupt stack; it is not a guest build
or a high-water receipt. The replay below describes the original red/green
comparison; use the prior revision for the original strict error.

## Replay

From the repository root, use a new scratch directory, and preserve the
strict build error before testing the initialization-only edit:

```sh
T=$(mktemp -d)
D="$PWD/codesign/rdram_placer"
V="$PWD/benchmarks/n64/g3_champ16k_runtime_v1"
N64_INST="$HOME/.local/share/n64-toolchain"
target_compile() {
  "$N64_INST/bin/mips64-elf-gcc" \
    -DN64 -march=vr4300 -mtune=vr4300 -mabi=o64 -std=gnu17 -O2 -Wall -Werror \
    -fstack-usage -ffunction-sections -fdata-sections \
    -I"$V" -I"$D" -I"$N64_INST/mips64-elf/include" -c "$1" -o "$2"
}
target_compile "$D/falcon_w8_text.c" "$T/pre_fix.o"
sed -e 's/^        unsigned len;$/        unsigned len = 0;/' \
    -e 's/^        int64_t id;$/        int64_t id = -1;/' \
    "$D/falcon_w8_text.c" > "$T/falcon_w8_text.c"
for f in "$T/falcon_w8_text.c" "$D/falcon_w8_text_encode.c" \
    "$D/falcon_w8_cart_bpe.c" "$V/visitor_cart_reader.c"; do
  target_compile "$f" "$T/$(basename "$f" .c).o" || break
done
cat "$T"/*.su
"$N64_INST/bin/mips64-elf-size" -A "$T/falcon_w8_text.o"
```

The next target candidate needs a corrected strict build and a scope-separated
linked map. Budget a non-aliasing caller scratch lifetime or prove that the
final caller, PI/cache callbacks and interrupts fit the inherited stack.
Tie the map, attributed asset extent, exact encoded 14-ID control and full
output parity to that candidate; do not reuse the pre-tokenized baseline
receipt as runtime-encoded parity.

## Stream spans instead of retaining a 1,024-element stack array

The standalone encoder now consumes validated spans synchronously and lets
cart BPE copy completed span IDs directly into the bounded output. It no
longer stores all spans or a duplicate temporary ID array. The segmentation
API is still available for tests. All UTF-8 is validated before invoking a
visitor; on capacity/visitor error, the output count remains zero.

With the same target compiler and flags, the conservative nested local-frame
sum is **9,920 B**: encode 64 + UTF-8 scan 7,344 + punctuation 72 + split 88
+ digits 80 + encode visitor 48 + BPE 2,168 + reader 56. This is **16,112 B**
below the old segmented path's 26,032 B. Local frames still omit ancestor,
libc, PI callbacks and interrupt stack; do not use this as a guest watermark.
The computed path includes BPE nested inside segmentation, unlike before.

Full host differential totals depend on the test interpreter's Unicode
database: the sampler takes every third scalar and all non-alphanumeric
scalars. UCD 16.0 selected 1,016,768 in that sweep; UCD 17.0 selects
1,013,664. This explains the 3,104-case count difference between the original
checked-in receipt and the UCD 17.0 pre-stream baseline, which passed all
1,036,745 selected comparisons and the four bank prompts. Compare the
streaming rerun to the pre-stream baseline under the same UCD.

The streaming and pre-stream UCD 17.0 host audit JSONs match byte-for-byte
(trajectory digest `5837f7cf…`, 1,036,745 cases plus the four bank prompts).

### Real prompt traffic, projected alignment only

The new cart-encode traffic receipt captures the streaming C callback
sequence on all four pinned, rendered bank prompts. The actual model
prompt #1 still yields the same **14 IDs**. For a *hypothetical*
512-byte-aligned SC64 placement, the unchanged cold single-page reader
requests **115 PI packets / 42,116 B** for its encode alone; 82 hash page
fetches visit 47 distinct pages. Across the four prompts, the range is
88–155 packets and 29,816–57,516 B, plus two small init reads. This is not a
timing claim or proof of linked placement. Repeated hash pages are a
concrete cache-sizing lead. Verify the actual linked offset and pi
ownership before spending time on any caching change.
