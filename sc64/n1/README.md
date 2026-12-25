# Tensor64 N1: a tiny language model on a Nintendo 64

A retro hobby project. A real N64 with a SummerCart64 (SC64) flash cart writes text with a small
language model, one token at a time. You pick a built-in prompt with the controller and watch the words
appear. Once the files are on the SD card, no PC is meant to be involved (see "Known limits").

You need an N64 with the Expansion Pak, an SC64 with an SD card and its menu, and a controller.

## Using the demo

Open `Tensor64 N1.z64` in the SC64 menu. Loading takes a few seconds, then the prompt list appears.

| Input (D-pad, C buttons or stick) | Action |
|---|---|
| Up / Down | choose a prompt |
| Left / Right | switch between **Varied** (default) and **Exact** |
| A or Start | run the prompt |
| B | stop and go back to the menu |

- **Exact**: always the most likely next token (greedy).
- **Varied**: sampled, with repetition penalty 1.2, top-p 0.9, top-k 40; temperature 0.7 for story
  openers, 0.3 for questions. Seeds cycle through 1 to 10, so the same seed gives the same text.
  A prompt can list seeds to skip in `demo-prompts.jsonl`.

The screen shows the time per token; a red **Stopped:** message names a fault. The newest source has five story openers and three questions, in a scrolling list. The question prompts
are still being tested; earlier builds have the five openers only.

## Where things live

| What | Where |
|---|---|
| Program | first 2 MiB of the cartridge ROM |
| Model weights (about 64 MB) | cartridge ROM, after the program |
| Gains and lookup tables (`resident.bin`) | ROM, loaded into RAM at start |
| Engram table (512 MiB) | SD card, `t64n1/engram-<hash>.bin` |
| Stored prompt states (newest builds) | ROM |

The model has two entry layers, five routed layers of 256 "experts" each (every routed layer is visited
three times per token) and one exit layer, with a 2,048-token vocabulary and a 128-token window.
Weights used on every pass are kept in RAM; experts are read from the cart as the router picks them.

The Engram table is a big learned lookup indexed by the last few tokens. Each token reads up to eight
64-byte rows from the SD card. The file name contains a hash of the table, so a ROM built for another
model will not open it.

## Building and testing

The decoder is `n1.h` (portable C) with the N64 back ends in `n1_rsp.h` and `rsp_*.S`; `demo.c` is the menu.
`step5.sh` runs from this folder on the main computer and drives a second machine that has the libdragon
N64 toolchain (`N64_INST`) and the SC64 on USB. `NAME` is a new label for each model export.

    bash step5.sh build EXPORT.npz NAME   # no console needed
    bash step5.sh test NAME               # needs the console
    bash step5.sh card NAME               # only after a passed test
    bash step5.sh soak NAME               # optional, about an hour: all prompts, sampled seeds

- **build** checks the export, packs the ROM image and SD table (`../image/pack_n1.py`), computes the
  expected output with the C decoder on the host, stores the prompt states and builds the ROMs.
- **test** runs two sampled self-test ROMs on the console, then reads all 1,280 experts at the
  fast cart timing and compares them with slow reads.
- **card** copies the table and demo ROM to the SD card and reads both back.

**"Exact" test** means: for every generated token the console's token id and the CRC32 of all 2,048
logits equal those of the C host program (`n1.h`, the same source the console builds from). In the
newest builds the stored prompt states must also match. It does not check what is drawn on screen.
(This is a different "Exact" from the menu setting.)

### Not self-contained yet

You cannot rebuild from this folder alone. You also need:

- a model export (`.npz`), its tokenizer JSON and the cartridge layout plan that `pack_n1.py` reads;
- FatFs headers and generated `.inc` files that the build copies from an existing build folder
  (see the first line of `Makefile`);
- a console runner and `sc64deployer`; the scripts have paths, a cart serial number and a remote-controlled
  power plug specific to our bench, which you must edit;
- Python with `numpy` (and `tokenizers` for the text preview), and a C compiler.

## Writing RSP kernels

- An SP DMA takes DMEM cycles from the RSP core (measured on the console): a kernel that loads nearly every
  cycle loses about one cycle per 16 bytes transferred, whatever the transfer size. Double-buffered transfers
  otherwise hide under the computation, so fewer core instructions or fewer bytes make a kernel faster; longer
  transfers do little. ares does not show this: time a kernel change on the console.
- A COP0 write shows two cycles later (n64brew): leave an instruction between a DMA length write and the
  next DMA_FULL or DMA_BUSY read.

## Speed (measured on the console)

Latest build with a completed console test recorded here: commit `7eb13d23b`, current interim weights
(mcS-4096), original SC64 gateware.

- **About 0.49 s per token** (486 ms mean over the self-test), slowest 0.52 s.
- Exact 590 of 590 and Varied 707 of 707 generated tokens matched the host; all experts read correctly.

Newer builds (stored prompt states, more speed work, the scrolling menu, question prompts) are **still
being tested**, so no figure is given for them.

## Known limits

- Built-in prompts only; no free typing. Prompt plus reply fit in 128 tokens.
- The weights are an interim checkpoint, not the final model. Expect a toy: early text was fluent but
  repetitive, and answers should not be trusted as facts.
- Controller use and starting from the cartridge menu without a PC had not been checked by a person
  when this was written. The self-tests do not press buttons.
- A rare cartridge read fault after SD access has a workaround; its trigger was never identified.
- A failed SD read should show "Stopped: SD read". This was tried with an injected failure in an emulator,
  not with a really failing card.

Author: Claude Sonnet 5.6, sub-agent of tensor64-sc64 session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679
(written December 22, 2026)
