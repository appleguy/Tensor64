# Falcon W8 runtime-prompt TestFS diagnostic

This is a separate offline image, not a replacement for either retained Falcon
ROM. The TestFS decoder reads pinned bank record 1 and encodes its 14-ID chat
prompt from the embedded cart tokenizer at runtime. The decoder receives the
fresh IDs only if they exactly match the bank record; no pre-tokenized fallback.
`W8_PROMPT_CART` separates tokenizer init and encode PI read counts and bytes.
The decoder writes this marker through its SRAM logger and flushes it before
prefill. The model weights remain an embedded TestFS bank, not raw SD.

Build (from Tensor64, with the pinned local libdragon toolchain and assets):

```sh
make -C benchmarks/n64 -j4 falcon_w8_runtime_prompt_testfs \
  FALCON_W8_CART_ENCODER=/absolute/path/to/falcon-encoder.bin \
  FALCON_W8_BANK=/absolute/path/to/falcon-w8.bank
```

Use the target's relative build directory: the libdragon RSP binary-object
symbol names depend on the path. The encoder is SHA/length checked before
staging. The default decoder and other build targets do not use this path.

Offline build receipt, 2026-11-18:
- ROM SHA-256: `1b20956d39f57015b6857665d6e1b0b7f6fd9292449fe9ad2ee460f50997262b`.
- The ROMPAK TOC points to DragonFS at ROM offset 434,336. Its bytes match the
  generated DFS SHA-256
  `32540e714d1d8e81c99d69011dc9784ca55e1f936524f2368a7b4b1803b2c0f4`.
- The DragonFS lookup resolves `model_tokenizer.bin` to ROM offset 434,848,
  length 1,506,868 and SHA-256
  `07c11b0b33d01e3e8649998f977b5e2d24ad16e71366a3c3f68ec72cfa304bd9`.
  Its PI range is `[0x1006a2a0, 0x101da0d4)`, outside the USB aperture.
- `model_weights.bin` resolves to ROM offset 1,942,176, length 103,346,176
  and SHA-256
  `ecfc7e7a194890e285d998e91f613cf255030f928fbdf213db115cba9c8cb0a1`,
  the same bank as the previous full-prompt image.
- The target map records `__bss_end = 0x80061918` (previous full-prompt
  TestFS image: `0x800546b8`). The 9,920 B host-reviewed target local-frame
  bound for the tokenizer is not a whole-call-stack bound. Exact ELF disassembly adds
  main/decoder/generation frames of 160/152/1,120 B, and adapter/callback
  frames of 144/72 B, for a subtotal of 11,568 B before libc, nested DMA
  or interrupts. The general interrupt entry reserves 576 B. Linked sbrk
  starts at BSS end and caps heap at RDRAM end minus 64 KiB. These are
  static facts, not measurements of boot SP or stack high-water usage.

The exact build disables the asynchronous Falcon ring and hardware telemetry.
The preceding TestFS read completes synchronously, as do the tokenizer reads
and the following SRAM flush. No tokenizer PI transaction survives to prefill.
Before any tokenizer PI reads, the diagnostic checks the exact target SP:
8 MiB RDRAM, aligned KSEG0 stack and at least 32 KiB below the current
frame before the linked heap ceiling. SRAM reports SP and remaining
reserve on success. This does not measure stack high-water usage.
The one-shot Ares run for this exact image booted and emitted the fresh-ID
marker before prefill. Its early SRAM SHA-256 is
`38aff00452e2ee5b4e1d55cb5cd7b382d663c27fdcfe5c681d605e597eab6c4f`.
Ares reported SP `0x807ffa58` (64,088 B above the heap ceiling). The 2
init reads / 40 B and 116 encode reads / 42,116 B match the host callback
replay at the exact linked PI base. These are transaction counts, not timings.

Final acceptance requires successful DONE and the same 32 generated IDs and
CRCs as the native oracle. The early snapshot does not establish final parity,
physical PI timing, or hardware qualification. Lane 957 remains held.

After the existing process exits, audit its immutable launch, native oracle,
terminal receipt, and final SRAM with:

```sh
python3 -m scripts.audit_falcon_w8_runtime_prompt /path/to/ares-headless-01
```

The verifier rejects missing terminal evidence, a misplaced runtime marker,
a linked PI or stack mismatch, and divergence in any token ID or logits CRC.
It is pinned to this specific guarded image and one-shot launch.

## Terminal result — Ares only

The independently guarded run exited successfully with a valid terminal
SRAM receipt and passed the pinned verifier. The cart encoder produced
all **14** expected input IDs at runtime; all **32** generated token IDs
and **32** logits CRCs matched the native C sampler, with no divergence.
The [receipt](runtime_prompt_testfs_receipt.json) binds the ROM, launch,
oracle, final SRAM and startup stack/PI observations. This proves one
TestFS prompt for this exact emulator image, not raw SD, broad prompt
coverage, physical parity, or 750 ms/token. It does not release lane 957
or authorize accessing the console that is showing an assertion.
