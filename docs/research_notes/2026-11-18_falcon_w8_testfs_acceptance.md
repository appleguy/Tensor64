# Falcon W8: offline acceptance for an independently supplied TestFS capture

## Accepted corrected-candidate capture (2026-11-18 16:39:54Z)

A distinct, bounded, fresh-save Ares run of the corrected `b3fa463d…` ROM
exited 0 and emitted successful DONE. The pinned checker confirmed
**32/32 token IDs and 32/32 logits CRCs**, with no divergence, against
the independently built context-64 C sampler on the same real-data bank.
See the [parity receipt](../../benchmarks/n64/falcon_w8/ares-parity.json)
and the [runbook](../../benchmarks/n64/falcon_w8/RUN.md). The prior lane
957/ROMs remain held and were not restarted. No physical SD, untruncated
prompt, display parity, console latency, or public PR is attested.

## Original gate and candidate preparation

Lane 957 stays held (b-5fbif.19). This is a consumer for future evidence,
not permission to launch Ares or touch the console. No earlier incomplete
capture has become a result.

Use `scripts/audit_falcon_w8_testfs.py` for the corrected 32-token TestFS
candidate described below, not either retained lane-957 ROM. It requires
independently pinned SHA-256 values for ROM,
SRAM and a native oracle containing **exactly 32 rows**. For the retained
one-token-prompt diagnostic use `--context 64 --max-prompt 1 --prompt-tokens 1`
and pin `--prompt-index` independently (1 if selecting the retained host
diagnostic’s bank slot). The run
owner must bind the ROM and matching native W8 oracle to the same bank,
prompt selector/truncation and numeric build contract before comparison.
SRAM carries neither a ROM hash nor the input token IDs: the checker cannot
independently recover those associations. Record the external run-to-ROM
and oracle provenance alongside its output; checked digests alone do not
constitute that receipt.

Exit 0 requires all IDs and logits CRCs exact, with a single TestFS marker,
one aligned full-size `W8_HEAP_SLAB` span contained in the observed heap
below the 8 MiB stack reservation, matching init, one prompt marker
matching the independently pinned index
and count, indices 0..31 in order and a single exact successful DONE
after the last row. Exit 1 reports the first mismatch from a complete
capture. Exit 2 writes no JSON for invalid/incomplete evidence, including an
oversized oracle, ambiguous DONE or a torn last line. Save to a scratch
receipt and promote only after status 0 and provenance checks; never
pre-create the canonical Beads result file. Passing the one-token diagnostic
does not cover an untruncated prompt, decoded piece bytes, physical raw SD
or console parity/latency. No changes to the held branch were made.

## Separate allocator-owned TestFS candidate (am-9862)

Source: local branch `t64-falcon-w8-allocator-candidate-20261118`,
commit `67311c7a` based on `440b13f84`. Only the W8 slab allocation and
bounds check changed; numeric code/flags, bank, prompt 1/cap 1, context 64
and max-new 32 are preserved. Build command in that checkout:
`make -C benchmarks/n64 -j4 falcon_w8 FALCON_W8_TEST_FS=1`.
No SD build, guest launch, old-lane changes or PR publication.

- TestFS ROM SHA-256:
  `b3fa463dc3da737a2af3a63c5557c169b5b9b1847d78d938cb4a242123f813c9`.
  Its actual DragonFS `model_weights.bin` resolves to the unchanged
  103,346,176-byte W8 bank, SHA-256
  `ecfc7e7a194890e285d998e91f613cf255030f928fbdf213db115cba9c8cb0a1`.
- Sibling ELF SHA-256:
  `f862db2eb1b10025dd4f5d19f614268a74cbc31aaa689efceaef7a5c1510db03`.
  The linked call at `0x8001ab18` is `memalign(16, 0xee800)`,
  with a null branch. The largest pinned slab is exactly 976,896 B.
  Linked `sbrk` starts at `0x800544d8`, rejects growth past
  `0x807f0000` at 8 MiB, and stage 3 sets SP to `0x807ffff0`.
  Thus a successful allocation cannot overlap the reserved stack.
  This does not prove that all guest allocations fit or how far the
  stack descends in practice. The build records and checks the heap
  interval in `W8_HEAP_SLAB` before INIT.
- Apple Clang ARM64 native oracle from the unmodified baseline decoder
  at `440b13f84`, using the recorded exact-context plan and the same
  padded bank. Disassembly confirms ±2047. The native executable
  exited 0, with 32 ordered IDs and CRCs, context 64, prompt 1/cap 1
  and both successful terminal markers. Oracle text SHA-256:
  `149e13305a36f499c76d9f6f9e8be7b278d7cdae77c2531f3e4572d70c482ff6`.
  This is the independently generated host side, not guest parity.

Private evidence: `Tensor64-Private/results/falcon-w8/allocator-candidate-20261118/`
contains the ROM, ELF/map, build and disassembly receipts, baseline
native invocation and binary, oracle and artifact hash list. Both old ROM
hashes still match their retained pins. Next evidence is a distinct,
bounded run of the **new** hash with a fresh SRAM save and recorded
ROM-to-run binding; do not restart lane 957. No W8 parity claim until
all 32 IDs and CRCs, allocator marker and terminal marker are verified.

## Numeric preflight: do not substitute the earlier Q15 host oracle

The retained TestFS and SD ELF SHA-256s are in the
[stack receipt](../../codesign/rdram_placer/falcon_w8_stack_slab_receipt.json).
Their `sd_quantize.constprop.0` functions clamp to ±2047
(TestFS instructions at `80018af0`/`80018b2c`; SD at
`80018ab0`/`80018aec`). The ARM64 `host` binary also uses ±2047;
`host-q15` uses ±32767 (at `0x1000040fc` inside `_sd_quantize`;
scale immediate high halves at `0x100003fe0` are `0x44ff` and
`0x46ff`, respectively). The
[read-only receipt](../../codesign/rdram_placer/falcon_w8_readout_receipt.json)
binds both binaries, terminal logs and exact 128-row oracle texts. The
runs both log prompt index 1 with one token and context **192**. The
first 32 outputs match in only **1 ID and 0 CRCs** between the two
retained hosts. This comparison distinguishes the artifacts; it does
not isolate the effect of changing the clamp. In particular, it does
not by itself sign the bank invocation or certify the context-64 target.
For the next authorized parity test, require a separately pinned native
oracle with the exact context 64, 32-token build, same prompt/truncation,
bank and numeric contract. Do not simply bless a slice of either old
context-192 output.

Offline scan of the actual bank's 2,319,360 real g32 body groups and
32,768 tied head rows shows why **no wrap** is not the current end-to-end
math contract. Signed shift-by-8 readout permits unshifted dots of
−8,388,608 through +8,388,607. At ±2047 the body's largest possible
group dot magnitude on this bank is 5,338,576 (max group L1=2,608).
The head sums across 512 columns before the single readout: every row
has a sign-aligned activation-box witness exceeding the positive
limit. Row 14,500 (L1=21,807) can produce dot 44,638,929 and readout
−1,457,336,064. This is a constructive bound, **not** a measured wrap
rate or proof that model activations hit the witness. The largest
universal symmetric clamp for this bank's head would be 384; do not
substitute it or silently widen the accumulator in a layout-only candidate.
Preserve modulo-32-bit readout in the parity control. If native and
target diverge later, capture the first differing body's pre-readout dot
and the tied head's pre-readout int64 dot, shifted int32 and wrap count
as separate diagnostics, before evaluating a new quantizer.

Reproduce without running any sampler:
`python3 codesign/rdram_placer/audit_falcon_w8_readout.py --root PRIVATE_FALCON_W8_RESULTS`.
Disassembly references use `otool -tvV` and
`mips64-elf-objdump -d --disassemble=sd_quantize.constprop.0`.
No rebuild, new Ares diagnosis, console run, or hold change.

## Real-data provenance: exact retained cache-to-bank comparison

The [CPU receipt](../../codesign/rdram_placer/falcon_w8_cache_receipt.json)
binds the padded bank digest, an ordered SHA-256 inventory of the 217
selected cache files, and the original safetensors hash reported by the
bank manifest. The verifier decoded the original group-major slabs and
compared each group to the corresponding source tensor columns:

- **216 body projections:** 74,219,520 signed codes and 2,319,360
  live group metadata words match, including the exact binary16 row
  bases and Q0.15 group codes. All 192 padding rows are zero. The cached
  effective scales equal the scales reconstructed from their stored fields.
- **One tied head:** 16,777,216 signed codes and 524,288 metadata words
  match the cached W8 row tensor, including repeated binary16 row
  scales and unity Q0.15; no separate embedding weights were required.
- **169 nonmatrix tensors:** all 537,344 bytes match the original model
  after the declared FP32 transformations, including the convolution
  channel slice and `A = -exp(A_log)`.

This closes a data-lineage check, not the Ares gate: it does not establish
independent GPTQ recalibration, tokenizer/prompt verification, host/guest
arithmetic parity, or which ROM ran historically. Preserve this exact bank
for the first corrected diagnostic; there is no evidence here to repack
its weights. The old stack defect and incomplete SRAM still block reuse
of the old ROMs. No build or run of lane 957.

Replay from the repository root with the existing CPU quant-study Python:
`python -m codesign.rdram_placer.audit_falcon_w8_cache BANK QCACHE --model MODEL_SAFETENSORS`.
The checked receipt contains no weights.

## Prompt and display table provenance

The [offline receipt](../../codesign/rdram_placer/falcon_w8_prompt_table_receipt.json)
binds the bank and manifest to the retained tokenizer, chat template, and
generation config. An independent Jinja render and native tokenizer encode
matched **all four** on-bank records, including exact IDs, labels, and
padding (17/14/19/15 IDs). Header stops 11 and 228 are the source
`<|end_of_text|>` and `<|im_end|>`, respectively.

The held decoder takes a **left prefix** when limiting a bank prompt.
At caps 1 through 4 the four records are indistinguishable to the model;
cap 1 always feeds ID **709**, a newline, not user content. At cap 5
their input prefixes first differ. Consequently matching one-token
outputs cannot independently confirm the prompt selector or establish
coherence. The offline SRAM checker now requires the exact observed
index and count in the `SMOL_PROMPT` marker, ordered before any output.
The marker does not contain actual input IDs. External ROM/bank/host
run binding and a later admitted untruncated parity test are still required.

All **32,768** byte pieces reproduce the legacy table policy, but the
policy leaves all 524 added-token IDs empty. Only 332 are source-special;
the other **192** decode to nonempty nonspecial text in the source
tokenizer. The 89 overlength pieces are a separate omission. Raising the
display cap or changing the table's transport will not restore those
192 IDs. Preserve legacy display bytes for the first parity control;
qualify any display correctness change separately.

Replay from the repo root:
`python -m codesign.rdram_placer.audit_falcon_w8_prompt_table BANK MODEL_SNAPSHOT MANIFEST`.
No builds or emulator runs were performed.

### Native harness preflight (no build)

The retained native runner at `440b13f84` derives
`T64_SMOL_MAX_CTX = tokens + 64`. Passing `--tokens 32` to it therefore
builds **context 96**, not the TestFS target's **context 64**; asking it for
128 outputs builds context 192. A 32-row log alone is not a context match.

`python -m scripts.plan_falcon_w8_native_oracle BANK --prompt 1 --cap 1`
is a read-only plan for a future **separately authorized** exact native
compile, with explicit context 64, max-new 32, pinned input ID 709, and
expected clamp ±2047. Its argv is a template, not a receipt. Record and
independently verify the source checkout, actual compiler/flags, executable
hash and clamp, input bank hash, invocation, exit status, and stderr. The
helper never invokes a compiler or sampler. After authorization and a
successful run, its `--check-stderr` mode requires one exact init and
prompt, 32 ordered matching sampler token/CRC rows and positions, and both
successful terminal markers. It emits candidate oracle text and its hash,
not a claim about which binary generated the log. Both archived logs were
checked and rejected on the wrong context without producing oracle text.

### Verify that the TestFS ROM actually selects the pinned bank

Before comparing SRAM, run
`python -m scripts.verify_falcon_w8_rom_bank ROM --rom-sha256 INDEPENDENT_ROM_SHA`.
This follows the early aligned [ROMPAK TOC](https://github.com/DragonMinded/libdragon/blob/trunk/src/rompak.c)
to the sole `.dfs` image, then uses the DragonFS 2.0
[hash/filename lookup](https://github.com/DragonMinded/libdragon/blob/trunk/src/dragonfs.c)
for `model_weights.bin`. A matching copy at an unrelated address is not
enough. The selected bank must match the exact SHA-256 and all 103,346,176
padded bytes of the cache-verified bank, not just the 103,345,920 logical
bytes logged by the decoder. Use the same bank hash in the native run pin.

The [retained static receipt](../../codesign/rdram_placer/falcon_w8_rom_bank_receipt.json)
finds that exact file 379,312 bytes into the old TestFS ROM. The physical
SD ROM is intentionally not eligible for this check. The static receipt
does **not** clear the old stack collision, prove which ROM Ares ran, or
replace the build/launch and SRAM provenance requirements. Lane 957 stays
held; use the preflight on a separately authorized corrected build before
any new parity capture.
