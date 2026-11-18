# Falcon W8 runtime-prompt TestFS diagnostic

This is a separate offline image, not a replacement for either retained Falcon
ROM. The TestFS decoder reads pinned bank record 1 and encodes its 14-ID chat
prompt from the embedded cart tokenizer at runtime. The decoder receives the
fresh IDs only if they exactly match the bank record; no pre-tokenized fallback.
`W8_PROMPT_CART` separates tokenizer init and encode PI read counts and bytes.
The model weights remain an embedded TestFS bank, not raw SD.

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
- ROM SHA-256: `158ef27eb395e87295460fb94d3e0ab4f0ac404b13e6a6b77b7f291b72c889d2`.
- The ROMPAK TOC points to DragonFS at ROM offset 433,968. Its bytes match the
  generated DFS SHA-256
  `32540e714d1d8e81c99d69011dc9784ca55e1f936524f2368a7b4b1803b2c0f4`.
- The DragonFS lookup resolves `model_tokenizer.bin` to ROM offset 434,480,
  length 1,506,868 and SHA-256
  `07c11b0b33d01e3e8649998f977b5e2d24ad16e71366a3c3f68ec72cfa304bd9`.
  Its PI range is `[0x1006a130, 0x101d9f64)`, outside the USB aperture.
- `model_weights.bin` resolves to ROM offset 1,941,808, length 103,346,176
  and SHA-256
  `ecfc7e7a194890e285d998e91f613cf255030f928fbdf213db115cba9c8cb0a1`,
  the same bank as the previous full-prompt image.
- The target map records `__bss_end = 0x80061858` (previous full-prompt
  TestFS image: `0x800546b8`). The 9,920 B host-reviewed target local-frame
  bound for the tokenizer is not a whole-call-stack bound; the adapter and
  its callback add 160 B and 72 B local frames respectively before accounting
  for decoder ancestors, libc, DMA and interrupts.

This is static evidence only. Before admitting this standalone image, check
the actual stack/arena placement and PI call-site ownership for this exact ROM.
Then require the fresh-ID marker and compare the same 32 generated IDs and CRCs
with the native oracle. No emulator, SRAM, physical PI timing, or hardware
qualification is claimed. This image is not a reason to restart lane 957.
