# Retained Falcon W8: tokenizer residency and full-prompt memory gap

**Static inventory and one retained Ares init sample, not a new run.**
Source: held branch `440b13f84`, explicit `falcon_w8` SD and TestFS
targets. The worktree, ROMs and bank were read only. No device was accessed.

| Retained sibling output | ROM SHA-256 | ELF static RDRAM end (exclusive) |
|---|---|---:|
| Raw SD | `9b04f1fddce144f5f2469dbc5ac4bb217612d3389bf0b98711104abafb6b0a3d` | `0x80053118` |
| Ares TestFS | `701983cd4dfb936c29b5d42b5f9d9672f55e809cf283f112d82847f5dc40c60b` | `0x80054478` |

Each ROM contains its sibling stripped executable and DFS byte-for-byte. The
RDRAM spans above come from the corresponding **unstripped** sibling ELF; the
difference is 4,960 B. Both contain the stripped ELF at byte 7,424; DFS
starts at 371,120 (SD) or 378,800 (TestFS). The padded bank is embedded
only in TestFS, starting at byte 379,312. A filename and these sibling files are not a sealed
run-to-ROM identity receipt.

## What is resident today

- FP32 Mamba state: **4,718,592 B**; FP32 convolution state: **258,048 B**.
  Context-64 FP16 KV: **786,432 B**, plus a separate **24,576 B** scale
  allocation. This is not the previous W8 g64 placement with a FP32-ROM ELF.
- One **976,896 B** aliased staging slab occupies
  `[0x80711800, 0x80800000)` in the assumed 8 MiB configuration. This is
  separate from the heap; the SD sector bounce and geometry buffers are
  static, already covered by the ELF span. Do not count one slab twice.
- The raw-SD ROM does **not** contain the tokenizer asset. Its bank has a
  decode-only table at byte **544,576**, length **318,107 B** (8 B header,
  131,076 B offsets, 187,023 B pool). SHA-256:
  `b5c17a3947177b47a7b8985d66c07016b4ee99c64a4447cae0821202b1e4ddb8`.
  The TestFS ROM embeds the bank and is **not** evidence of a physical SC64
  layout. The current raw-SD reader fetches offsets and the piece using
  separate requests; worst-case **2,048 sector bytes** for one displayed
  piece, excluding retries. The table is already not kept wholesale in
  RDRAM, so moving it to SC64 primarily removes those raw-SD reads; it does
  not recover 318,107 B of runtime RDRAM.
- The asset has 524 zero-length entries and 89 pieces longer than the
  current 48-byte display cap (maximum 256 B). The current reader returns
  no display bytes for such long pieces. IDs and logits CRCs alone do not
  cover this. A placement-only change and a display-correctness change
  should have distinct acceptance checks.
- The bank contains pretokenized prompt records (17, 14, 19, 15 tokens).
  This table has no BPE merges or chat-template encoder and uses a different
  format from the LFM3 `T64TOKC1` visitor fixtures. Host prompt preparation
  remains required.

## Why the one-token init is not a full-prompt memory receipt

The retained TestFS init reports `max_prompt=1`, `heap_top=0x806ac000` and
415,744 B between the heap break and the top-of-RDRAM slab. That is one
initial sample, neither a full-run maximum nor a stack/heap non-overlap
certificate. From the source's aligned allocation requests, changing the
prefill width from 1 to 19 adds at least **243,712 B**; a truncation limit
of 24 or more also sets a minimum allocated width of 24 and adds at least
**311,408 B**. Subtracting just those requests leaves 172,032 B and 104,336 B
respectively in an arithmetic subtotal before allocator effects. These are source request deltas against the sample, **not
predicted breaks**: allocator rounding/reuse, late allocations, stack reserve
and SD backend differences must be tied to the final candidate image.

## Owner-gated handoff

Keep lane 957 held. After W8 parity and release for integration, keep the
bank immutable as the first control and place a byte-identical decode table
in the candidate raw-SD ROM's DFS/SC64 SDRAM. Bind its actual linked offset,
length, alignment, extent and digest to the ROM receipt; route only the
table reads to cart PI. First compare every ID-to-piece result against the
controlled source contract, including empty, long and sector-edge pieces.
Then check a complete untruncated prompt against the matching host C sampler,
with IDs, logits CRCs and display decoding reported separately. Require
startup-to-terminal heap/stack/slab bounds and raw SD/PI traces from that
image before declaring physical residency or timing.

The read-only inventory helper is
`codesign/rdram_placer/falcon_w8_residency.py --bank BANK --sha256 SHA --elf ELF`.
It checks the bank digest and relevant ranges and prints the linked spans
and source-size inventory. It does not execute, place, or certify the image.

## Offline C readback for the proposed cart placement

The standalone host fixture in `codesign/rdram_placer/falcon_w8_cart_fixture.py`
extracts and hashes the exact retained bank table, rounds the 318,107 B
asset to a 318,112 B extent (five zero bytes), and exercises a C reader
with a synchronous mock of 16-byte-aligned PI reads. It byte-compares
all 32,768 IDs against an independent Python piece slice, separately for
each cap:

| Display cap | Matching rows | Long pieces suppressed | Max modeled PI request bytes per piece |
|---:|---:|---:|---:|
| 48 B (existing behavior) | 32,768 | 89 | 96 |
| 256 B (separate display change) | 32,768 | 0 | 288 |

The larger cap does not change IDs or logits but does change display
bytes; keep it a separate qualification. Even mode 48 uses at most a
272 B *fixture* bounce buffer; actual guest stack high-water and cache
coherency remain to be checked. C rejects misaligned assets, the USB
debug aperture and the save-envelope boundary. The fixture base is
arbitrary: it does **not** prove a DFS placement, that any target ROM
links these sources, or that SC64 PI observed these requests. The
numbers exclude transfer time, issue/poll cost, and arbitration.

Start after the existing hold release with the 48 B behavior-preserving
change only. Require the exact linked extent, byte digest, ROM/asset
non-overlap, real target cache/PI handoff, and token/CRC parity before
advertising residency or reducing the modeled SD service. Replay:
`python3 codesign/rdram_placer/falcon_w8_cart_fixture.py --bank BANK --sha256 SHA`;
the checked [receipt](../../codesign/rdram_placer/falcon_w8_cart_fixture_receipt.json)
was reproduced byte-for-byte without touching the held branch.

## Release blocker: retained stack and first body slab overlap

The earlier heap/slab check is **not** a valid memory safety gate for either
retained W8 ROM. This later read-only audit confirms a conflict, not merely
an unknown stack bound:

- In both exact ROMs, the actual stage-3 boot bytes load detected memory
  size from `0xA4000000` and set SP to memory size plus `0x7ffffff0` in the
  application's jump delay slot (`0x1130..0x1140` in the ROM). For 8 MiB,
  app entry SP is **`0x807ffff0`**. The linked `_start` leaves SP alone;
  `main` uses the inherited downward-growing stack. This matches
  [libdragon's stage-3 loader](https://github.com/DragonMinded/libdragon/blob/trunk/boot/loader.c#L352-L393).
- Both linked `sbrk` routines cap heap growth at memory size plus
  `0x7fff0000`, leaving **[`0x807f0000`, `0x80800000`)** above it.
  Both actual Falcon code paths instead assign the slab base using memory
  size plus `0x7ff11800`: **`0x80711800`**. They do not subtract the stack
  reservation. An init check against the heap break alone cannot detect
  this conflict.
- The pinned bank's initial embedding read is 589,824 B and stops at
  `0x807a1800`, below the stack. The initial body input-projection slab
  is 976,896 B and ends at `0x80800000`: all **65,536 B** of the reserved
  stack region lie inside that destination. Both raw SD and TestFS use
  the same destination geometry. The linked TestFS main and decoder
  save registers on that inherited stack, so the target is not merely
  overwriting unused high memory.

The [hash-bound receipt](../../codesign/rdram_placer/falcon_w8_stack_slab_receipt.json)
can be reproduced with `python3 codesign/rdram_placer/audit_falcon_w8_stack_slab.py
--rom-root RETAINED_BENCHMARKS_N64 --bank BANK`. The artifact and address
evidence establishes an unsafe layout, **not** the historical Ares exit
cause: there is still no sealed capture proving execution reached this
transfer or that these exact ROM bytes were running.

Do not rerun either old ROM. After explicit owner release, prefer an
allocator-owned slab that cannot overlap the inherited stack, or an
explicit fixed reservation below `0x807f0000` **with the allocator
capped below that reservation**. Merely lowering a raw pointer and
repeating the one-time heap check does not protect later allocations.
For the fixed alternative the slab would be
[`0x80701800`, `0x807f0000`); the retained P=1 heap break leaves
350,208 B before that alternative slab. Subtracting the earlier P=19
and P=24 request deltas leaves 106,496 B and 38,800 B respectively,
before allocator overhead/late allocations. Neither is a measured
full-prompt fit. Preserve the bank and GEMV math as controls, independently
verify the new link, and put boundaries before/after the first full body
read and scalar GEMV in the separately admitted bounded Ares diagnostic.
Retain the 32/32 ID+CRC plus terminal SRAM gate and later full-prompt
peak heap/stack evidence. No physical reservation or run was made.

## Exact W8 cart-SDRAM/SD split: capacity study only

This [static follow-up](../../codesign/rdram_placer/falcon_w8_hybrid_placement_receipt.json)
uses the pinned **g32** bank rather than the older g64 layout. It reserves
the exact retained raw-SD ROM length (1,425,408 B), an explicit 65,536 B
allowance for hypothetical link growth, and the 318,112 B aligned legacy
tokenizer. It only considers a single contiguous lower-cart window from
`0x10000000`, ending no later than `0x13800000` (before the USB aperture);
it claims no use of the upper region or actual lease/ownership of this one.

Choose whole unchanged slabs to minimize **worst-case nominal raw-SD
sector bytes**, with commands as tiebreak. Both DP cases use exact packed
capacity. If any head slab is left cold, count one full additional
embedding fetch in the worst case; if all 32 are resident, that embedding
read moves to cart as well. The input embedding fetch and full tied head
scan are distinct reads, not two copies of the live weight allocation.

| Cart window | Live resident head slabs | Packed cart weight B | Worst raw-SD sector B/token | Worst raw-SD commands/token |
|---:|---:|---:|---:|---:|
| Existing full-SD path | 0 | 0 | 103,199,232 | 12,849 |
| 16 MiB | 0 | 14,966,784 | 88,188,416 | 10,936 |
| 32 MiB | 32 | 31,739,904 | 70,814,208 | 8,793 |
| 48 MiB | 32 | 48,513,024 | 54,016,512 | 6,699 |
| 56 MiB | 32 | 56,899,584 | **45,622,272** | **5,658** |

The 56 MiB scenario moves 170 of 248 matrix slabs, leaving only
11,616 B above the declared reserve; do not assume a new ELF, manifest,
or uploader fits. It removes 55.8% of nominal raw-SD sector traffic by
moving the reads to PI. That is **not a 55.8% runtime improvement**:
neither PI segmentation/arbitration nor SD waits were measured.
Prefill, retry, and display requests are excluded. No dual-buffer
or peak-RDRAM fit is inferred, and the plan does not use the unsafe
retained high slab pointer. No image or device allocation was created.

Only reconsider a hybrid follow-up after the admitted one-token and
untruncated scalar W8 controls, and then bind an actual ROM/SC64 layout
and upload semantics, prove the held SD bank stays untouched, and
compare exact IDs/CRCs, display bytes and raw SD + PI traces. Retain
the simpler raw-SD baseline if safe cart admission or RDRAM fit fails.
Replay from the repo root with
`python -m codesign.rdram_placer.falcon_w8_hybrid_placement BANK RAW_SD_ROM --reserve-bytes 65536`;
`--full` emits the proposed address map, not an image or command.

### Runtime text variant: price both tables

For a hypothetical text-input successor, also reserve the separate pinned runtime
BPE encoder: **1,506,868 B logical, 1,506,880 B aligned**. It is not the
318,112 B aligned legacy display table. The [revised static receipt](../../codesign/rdram_placer/falcon_w8_hybrid_with_encoder_receipt.json)
keeps the same raw-SD ROM size reference and link allowance, then lays out
display table, encoder, and whole matrix slabs, in that order.

| Cart window | Packed cart weight B | Worst raw-SD sector B/token | Worst raw-SD commands/token |
|---:|---:|---:|---:|
| 16 MiB | 13,455,360 | 89,704,448 | 11,128 |
| 32 MiB | 30,228,480 | 72,326,144 | 8,980 |
| 48 MiB | 47,001,600 | 55,531,520 | 6,889 |
| 56 MiB | 55,388,160 | 47,134,208 | 5,845 |

Replay the same command with `--encoder /path/to/model_tokenizer.bin`.
The planner rejects a size or hash mismatch. These are packing results,
not observed traffic or a new linked image. Do not apply this surcharge
twice if a future candidate already includes the encoder in its ROM length;
reconcile the actual linked ranges instead.

## 750 ms/token transport screen: not a reason to build the hybrid yet

The 56 MiB split still issues **45,622,272 B of SD sector reads** and
**57,489,408 B of cart payload reads** per steady token, counting the
input embedding read separately from the tied head scan. Moving a slab
from SD to cart does not make it resident in RDRAM. Use this split for
capacity accounting, not as a route to the target by itself.

Two favorable relaxations of the full dense one-token sweep quantify
the gap. Count only **90,996,736 B** of actual one-byte signed codes
from the pinned bank's true matrix dimensions. Ignore metadata, padding,
the extra embedding read, compute, commands, retries and display. Give
weights **all 8 MiB of RDRAM**, including the bytes the real runtime
needs for state and stack. This leaves **82,608,128 B** external.

- **Shared PI path:** Delivering those external code bytes within 750 ms
  needs **110.14 MB/s** effective transport. The separate, CRC-correct
  [SC64 SDRAM PI control](2026-11-10_sc64_extended_flash_pi_v1.md)
  gives **19.468 MB/s** at 256 KiB/1 MiB, or **14,601,000 B** in the time
  budget, leaving a **68,007,128 B** gap. This is a comparison to a
  measured reference rate, not proof that the reference is a universal
  bus ceiling or the W8 SD rate.
- **Hypothetical independent paths:** Even grant a full 64 MiB cart
  cache, perfect SD/PI overlap and **25 MB/s** independent SD delivery.
  Together the two paths plus resident RDRAM provide only **41,739,608 B**
  per token, short by **49,257,128 B**. 25 MB/s is a favorable scenario,
  not an observed rate on the W8 path. The
  [existing SD contention probe](2026-10-17_sd_measured_v1.md)
  observed serialization at its tested SD-to-RDRAM/PI settings.

Keep exact scalar W8 parity as a correctness gate after release. Do not
prioritize a cart-split implementation, faster GEMV alone, or another
PI tuning sweep as a 750 ms path without a new budget that crosses this
gap. A later proposal needs a demonstrated reduction in bytes traversing
PI while preserving native codes and sampler results (for example,
lossless transport with measured decode cost), or evidence for a faster
transport/compute location. A different checkpoint or changed W8
arithmetic is not parity with this control. This screen neither proves
all exact implementations impossible nor reports measured Falcon
throughput.

Replay the [receipt](../../codesign/rdram_placer/falcon_w8_transport_gate_receipt.json):
`python -m codesign.rdram_placer.falcon_w8_transport_gate BANK RAW_SD_ROM`.

### Lossless codec check on the actual W8 code stream

A host-only replay compressed all 90,996,736 true signed code bytes in
original slab/group order after verifying zero code padding. Both
streams round-tripped byte for byte. Neither includes scales or other
metadata; the tied head is encoded once. This tests exact code
transport, not reconstruction of the full bank or console arithmetic.

| Host codec and framing | Encoded bytes | Bytes still crossing PI after granting 8 MiB free residency | Excess over 750 ms PI budget |
|---|---:|---:|---:|
| zlib level 9, 248 independent slabs | 86,238,803 | 77,850,195 | 63,249,195 |
| XZ preset 6, one stream | 86,823,968 | 78,435,360 | 63,834,360 |

The shared-path budget at the same 19.468 MB/s reference is 14,601,000
crossing bytes. Even granting the whole 8 MiB as permanently cached
**encoded** bytes gives a total code-encoding budget of **22,989,608 B**
(2.02 bits per true W8 code), before actual decoder scratch, scales,
control traffic, or time to decode. The better tested codec uses 7.58
bits per code and misses by more than 63 MB. The single XZ stream is a
size sensitivity check, not random-access or console decoder evidence.

Do not spend a ROM/FPGA qualification run on a port of either codec for
the 750 ms path. Reopen byte-transport compression only if a materially
different exact representation clears the byte gate on the same
hash-pinned bank with metadata and usable framing, then measure decode
cost separately. These two observations are not an entropy lower bound
and do not reject other dataflows or representations. The parity gate
and selected W8 bank remain unchanged.

Replay the [host receipt](../../codesign/rdram_placer/falcon_w8_lossless_receipt.json)
with `python -m codesign.rdram_placer.audit_falcon_w8_lossless BANK`
(Python 3.14.8, zlib runtime 1.2.12 for the reference run; codec builds
can affect encoded size).

## Full encoder tables: Falcon is not a drop-in visitor tokenizer

The pinned Falcon-H1-Tiny-90M-Instruct tokenizer can be represented as an
**offline** cart-reader fixture: 1,506,868 B logical (1,506,880 B aligned),
too large for the LFM3 visitor fixture's 756,776 B slot. A new linked extent
is needed; there is no candidate ROM or RDRAM recovery claim. The real host
C cart reader recovered all 32,768 vocabulary pieces, all 32,001 ranked
merges, all 524 literal added IDs and all 243 supplied ByteLevel byte IDs.
The 13 absent bytes (C0–C1, F5–FF) cannot appear in well-formed UTF-8. The
fixture encodes them as out-of-range sentinels, which the C reader rejects;
it never substitutes a vocabulary ID. The existing visitor build remains
strict by default.

Of the 524 literals, **192 are ordinary added tokens**, including LaTeX
forms such as `\boxed`; retaining just special tokens changes text IDs.
The fixture's literal list is a membership table, not HF decode metadata:
the retained W8 ROM display suppresses all added IDs independently and is
unchanged. For the full text-input path, match added literals first, then
replicate the exact Punctuation Contiguous → Unicode Split → ByteLevel
(no internal regex or prefix space) → ASCII digit isolation sequence.
The existing LFM3 tokenizer cannot supply these boundaries. Next gate:
compare independently segmented and encoded UTF-8 input against the pinned
host tokenizer on literal overlaps, punctuation, Unicode, digits and chat
framing; then compare the resulting untruncated prompt through the same W8
sampler. Do not load this fixture as an existing visitor asset.

For cold **present-pair** reads alone, 31,558 lookups needed one 512 B hash
page and 443 needed two in the host callback. Misses, substring/literal
lookup, segmentation, reuse between merges, PI alignment and timing are
not covered. This is not a per-token transport estimate.

Replay with `python -m codesign.rdram_placer.falcon_w8_encode_table TOKENIZER_JSON`
and compare the [machine receipt](../../codesign/rdram_placer/falcon_w8_encode_table_receipt.json).

### Host text input reaches the same full-prompt sampler input

An independent host regex frontend isolates Falcon literals, performs the
Falcon split sequence and sends the resulting raw UTF-8 spans to a C BPE
loop using the verified cart reader (not the host tokenizer's merge
implementation). Compared with the pinned tokenizer, **921 text cases
(12,151 IDs) matched**, including all 524 literal forms, seeded mixed
scripts/punctuation/control characters and spans to 512 B. The pinned
chat template reproduced all four complete bank prompts (17/14/19/15 IDs).
The 14-ID text path also binds byte-for-byte to the input of the retained
ctx64 TestFS run that matched the C sampler on 32 IDs and 32 logits CRCs.
That is a reproducible input join, **not a new emulator run or guest
encoding result**.

A cold mock-reader measurement on that 14-ID prompt used 82 × 512 B
hash-page reads and 33 × 4 B index reads during C BPE. It excludes literal
matching, asset initialization, cart alignment/bounce and all PI timing.
The host scanner uses Python Unicode/regex data; no universal Unicode
equivalence is claimed from the corpus screen. Port the segmentation and
an efficient bounded literal matcher using pinned Unicode tables, rerun
differentials on the actual C frontend, and qualify the new linked extent
and stack/PI costs separately. The old display and lane 957 stay unchanged.

Replay:
`python -m codesign.rdram_placer.falcon_w8_text_fixture MODEL_DIR BANK MANIFEST RETAINED_TESTFS_PARITY`.
See the [host receipt](../../codesign/rdram_placer/falcon_w8_text_fixture_receipt.json).
