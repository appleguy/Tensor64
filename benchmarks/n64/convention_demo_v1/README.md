# Ultra convention shell

**Current disposition: blocked, not ready for physical handoff.** Host state
and tokenizer checks pass. The first table binding produced incorrect live
tokens; after packaging the required menu rows, two Ares attempts reset during
live prefill with zero commits. Live attempts stopped at the task's two-failure
limit. Three-question parity, final-ROM memory validation, the 30-minute Ares
soak, and the complete final-ROM screenshot set remain unaccepted. The original
G1 generation objects and weights are preserved. `CURSOR.md` gives the next
diagnostic step and exact evidence paths.

T-35 wraps the historical G1 L110 decoder with controller-driven title, intro,
recorded replay, 24-question menu, live generation, and return states. It uses
libdragon's existing `graphics_draw_text` renderer and one 256×240 framebuffer.
The intro and menu copy come only from T-34's public `persona/ultra/convention_v1`
assets. The held-out panel is not an input.

`main.c` polls the controller, calls `demo_tick`, and draws committed text.
Title/intro/replay loop until a button opens the menu. D-pad wraps over all 24
questions; A asks; B cancels or returns to attract. Answers return to the menu
after 15 seconds, and the menu returns to attract after 90 seconds idle.
Output stops on exact EOS token 0, the per-question 64/96-token cap, or a bounded
display/input/runtime error. Count deltas include visible prefill and generation
time; the live rate is committed tokens divided by that elapsed time, with
32-bit wrap handling. It is distinct from the replay's recorded decode-only rate.

## Generation and media identity

`backend_l110.c` reuses the RSP adapter in `e2e_decoder_v1/main.c` without editing
that source. The old benchmark entry point is discarded by section GC. The
portable generation object, both RSP objects, and `weights.bin` are copied and
compared byte-for-byte against T-68's pinned historical 256-context G1 build:

`/Volumes/NVM/Tensor64-Private/working/sco292_l110_historical_256_builds_native_20261101/build_1`

The historical five-prompt sparse Engram pack lacks rows needed by the booth
menu. `pack_rows.c` runs the unchanged CPU core over the menu to collect its row
read addresses and copies those exact 66-byte trained rows into the original
G1 address-map format at cartridge address `0x10800000`. It stores no live
answer token sequences. The console still tokenizes and executes every model
step with the original generation objects and weights. A missing row stops
generation. This bounded package supports the fixed menu; it does not establish
arbitrary free-text coverage.

`replay_manifest.json` selects the independently recorded physical L110
160-token session (five answers). The shared `tools/demo_video_v1/capture.go`
validator checks its capture envelope, tokenizer/export bindings, CPU token
identity and CRC identity before asset generation. Each replay is visibly
labelled **REPLAY**, with recorded nominal-Count decode tok/s. Scripted copy is
visibly tagged **scripted**. To adopt T-68/T-13's replacement, change the replay
manifest's session/label and regenerate; shell code need not change.

All model/data artifacts remain **UNCLEAN**: historical continuations, no
convention-trained quality claim, no clean-data claim, no host timestamp timing
acceptance claim, and no lockbox training or scoring. Emulator evidence is not a
physical-console result. This slice never accesses an SC64, console or GPU.

## Keyboard relay design

The shipped mode is keyboard-free, with `Controller mode / keyboard off` on
screen. SC64 transport integration and arbitrary-input table coverage are not
enabled by this host/Ares slice. The optional transport passes complete frames
to `demo_relay_frame` **after** SC64 USB packet reassembly:

| Bytes | Field |
| --- | --- |
| 0–3 | ASCII `T64K` |
| 4 | Version 1 |
| 5 | Type 1: submit question |
| 6–7 | Big-endian payload length, 1–512 bytes |
| 8 onward | Raw question bytes, normally UTF-8; no terminating NUL |
| Last 4 | Big-endian IEEE CRC32 of header and payload |

Total frame size is 12 + payload length. Empty, oversized, embedded-NUL,
unknown-version/type, bad-CRC and non-menu/busy submissions are rejected. A
future USB receiver must bound its reassembly buffer to 524 bytes, accept only
one complete frame at a time, discard malformed frames and return a bounded
status to the host; it must not forward host token IDs or host inference.
The host keyboard relay handles editing and forwards bytes on Enter. ASCII
ByteLevel BPE runs on the N64 and matches the reference tokenizer for all 24
menu prompts. Non-ASCII input falls back losslessly to vocabulary IDs for the
individual UTF-8 bytes, without normalization or translation. The existing
ASCII font displays unsupported glyphs as `?`; it does not rewrite input
bytes. Context overflow is rejected. No TTS is present.

## Reproduction

Use an output directory under `/Volumes/NVM/Tensor64-Private`, outside Git:

```sh
bash benchmarks/n64/convention_demo_v1/build.sh OUTPUT_DIR
bash benchmarks/n64/convention_demo_v1/build_live.sh OUTPUT_DIR
go run benchmarks/n64/convention_demo_v1/compile_ares.go ARES_RECIPE_JSON \
  /Volumes/NVM/AI_Coding_Projects/Tensor64/benchmarks/n64/convention_demo_v1/ares_shell.cpp \
  OUTPUT_DIR/ares_shell
bash benchmarks/n64/convention_demo_v1/verify_live.sh OUTPUT_DIR
```

The Ares recipe is the saved successful local CPU-only core link command; the
compiler wrapper passes literal argv and specializes the frontend for Apple M2.
The reused Ares core archives are host-native. The console uses the installed
VR4300 toolchain with strict floating-point flags and the unchanged G1 objects.
No generation source or renderer is rebuilt with fast math.

`controller.tsv` exercises all shell states; `controller_bm1.tsv`,
`controller_bm9.tsv`, and `controller_bm24.tsv` select three actual menu questions.
`controller_idle.tsv` is the attract soak. `ares_shell` uses actual joypad events,
reads a stable observation block, records committed token IDs, and saves guest
framebuffer PPMs. It fails on guest exceptions, timeout, memory overflow, or
missing live commits. `verify_live.py` uses the independent tokenizer binding
and original CPU core to check token identity. `test_demo.c` covers state
transitions, caps/EOS/cancel, wrap handling and relay boundaries under sanitizers;
its simulated-clock soak is explicitly separate from the Ares soak.

See `PHYSICAL_MANIFEST.json` for the exact ROM, evidence, controller scripts,
completed checks and remaining checks before physical handoff.
