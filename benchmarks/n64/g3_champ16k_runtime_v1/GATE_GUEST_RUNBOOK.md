# Gate-guest build and console run (trained export, T75 sampler)

Recipe behind `working/t64_gate_guest_fast_dev_g1-*/` (Tensor64-Private). Verified against
`scripts/build_g3_stream_decoder_v1.py`, `run_sustained_physical.py --help`, and the retained
`g5l2/manifest.json`, `build_summary.json`, `run1/inputs.json` of `fast_dev_g1-1728458`.

**Provenance caveat.** The lane (t64-gate-guest) did not keep its literal shell lines. Flags below
are the ones the builder source requires and the manifest records; the order and the
placeholders are reconstructed. The one step with no tracked script is writing
`expected-t75.txt` (see step 3).

## 0. Inputs

| Item | Value for the DEV g1 builds |
|---|---|
| Trained export dir | `.../seed1996-final-g3/` (has `manifest.json`, `g3_rows.bin`, `z3_head.bin`, `g3_router.bin`, `sol11_bank.bin`, ...) |
| Checkpoint | file whose sha256 is `81bf07a6...` (SFT-A target: checkpoint `8f5d318a`) |
| Architecture json | sha256 `e86cfa93...` |
| Context | `--ctx 256` (required by `--g3-sustained*`), vocab 16384 |
| Prompts | `prompt.json`: `{"prompts":[{"name":"<id>","ids":[128 token ids]}]}`; for a chat-template prompt tokenize the templated text first and pad/trim to exactly 128 ids |
| Bank | `sol11_bank.bin`, 429,504,512 bytes, sha256 `4bcedd7c...` for the seed1996 export; extents (`bank_extents.json`) come from the SD verify ROM run |

## 1. Build the ROM (PI fast is on by default; `--g3-no-pi-fast` is the opt-out)

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
python3 scripts/build_g3_stream_decoder_v1.py \
  --output-root PRIVATE_NEW_DIR --builds g5l2 \
  --moe-e 10 --ffn 704 --moe-expert 640 --vocab 16384 --ctx 256 \
  --engram real --text-pad 4096 \
  --prompts prompt.json \
  --trained-export EXPORT_DIR --trained-checkpoint CHECKPOINT.pt \
  --g3-architecture ARCH.json \
  --g3-sustained --g3-physical --g3-sustained-profile --g3-t75 \
  --g3-ring-regions --g3-sd-extents bank_extents.json
```

Facts pinned by the manifest of the retained build: `moe_e=10`, `X5V6_F=704`, `X5V6_MOE_EXPERT=640`,
`X5V6_CTX=256`, `X5V6_VOCAB=16384`, `X5V6_TEXT_PAD=4096`, `X5V6_PI_FAST=1`, `-O2 -fno-fast-math
-ffp-contract=off`, sampler `t75-q6-rep13-full-history-v1`, DOM1 timing (5,4,15,0), router payload
208,896 B. `--trained-export` and `--trained-checkpoint` must come together, and the trained export
needs `--g3-sustained-host` or `--g3-sustained`. The exact extra flags the lane used for the
retained build (`--g3-sd-extents` vs `--g3-sd-base`, `--g3-ffn-expert-overlap`, `--g3-ffn-tile`,
`--g3-attention-pipeline`, `--g3-attn-align1024`) are reflected in `g5l2/manifest.json` under
`g3_runtime` (`ffn_expert_overlap`, `ffn_tile`, `attention_pipeline`, `ring_regions`, `input_row_cache`);
copy them from a retained manifest rather than from this list. Output: `PRIVATE_NEW_DIR/g5l2/{build/e2e_decoder_v1.z64,manifest.json,oracle/,source_prompts.json,...}`.

## 2. Ares check

```sh
bash benchmarks/n64/g3_champ16k_runtime_v1/run_ares_check.sh PRIVATE_NEW_DIR/g5l2 PRIVATE_RUN_ROOT NEW_RUN_NAME
```

## 3. expected-t75.txt (the host C sampler reference)

The build also compiles the CPU oracle `g5l2/build/host_engram_replay_f704_g5r2` (the T75 sampler
is staged into it by `--g3-t75`). Per `manifest.json: replay` its inputs are
`oracle/weights_full.bin oracle/prompts.bin engram_kv_fused.bin engram_norms.bin <bank> oracle/moe_experts.bin`
(usage line in `host_engram_replay.c`: `weights prompts fused norms rows [moe_experts]`, with the
bank file as `rows` in the sustained build). Its stdout lines (`idx in out crc*5 0`) are the
128-line `expected-t75.txt` (format seen in `fast_dev_g1-*/expected-t75.txt`). The literal redirect
the lane used is not in any tracked script; if the replay output does not match that 7-column format,
ask whoever owns `stage_t75.host()` before trusting a comparison.

## 3b. Put a new bank on the SD card (verified 2026-11-12, b-vi34)

Under `sc64_session`: upload a status-marked `sd_release` ROM (build `sd_release/` with
`make BUILD_DIR=...`), run `sc64deployer debug` until `G3_SD_RELEASE,init=0,release=0,reopen=0`, then
`sc64deployer -p <ftdi> sd upload BANK /tensor64/NAME.bin`. The deployer asks `Continue anyways? [y/N]`
about console power: feed `y` on stdin or it hangs. Next build `sd_file_verify/` with
`CFLAGS='-DBANK_PATH=\"/tensor64/NAME.bin\" -DBANK_BYTES=<bytes>u'`, run it, and take the
`G3_SD_EXTENT` lines into `bank_extents.json`; those extents feed `--g3-sd-extents` in step 1.
Use `--g3-sustained --g3-physical --g3-t75` (NOT `--g3-sustained-host`, which gives a ROM with no extents and greedy-q6).

## 4. Console run (through sc64_session only)

```sh
python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py \
  --build PRIVATE_NEW_DIR/g5l2 --verify-rom SD_VERIFY_ROM.z64 \
  --bank EXPORT_DIR/sol11_bank.bin --bank-sha256 <full bank sha256> \
  --expected expected-t75.txt --output PRIVATE_RUN_DIR \
  --verify-timeout 1200 --wait-timeout 3600
```

Pass means 128/128 token IDs and logits CRCs equal to `expected-t75.txt`
(`compare_tokens`); the retained DEV g1 runs gave 778.197 / 778.218 ms/token. Two runs per prompt.
The ROM must carry `T64STATUS1` (guard `require_rom_status`); builds from this script do.

## 5. Open questions for the next builder

- The new SFT-A checkpoint (`8f5d318a`) needs its own export dir from the b-vi34 pipeline; its
  `sol11_bank.bin` hash differs, so re-derive `bank_extents.json` and the bank sha256.
- Chat-template prompt: only the 128 ids matter to the builder; the template is applied by the tokenizer upstream.

## SD input-row card image (G3_INPUT_SD, --g3-rows-on-sd)
Raw sectors, no filesystem: sol11 bank at LBA 8192 (SD_BASE), g3_rows at LBA 1048576 (G3_SD_ROWS_LBA), row r at byte r*ROW_BYTES (D640 340 B, D512 272 B; rows straddle sectors).
Rows file: `<build>/build/obj/g3_rows_sd_lba.bin`. Image: `python3 sd_rows_card.py image ROWS OUT.img [--bank sol11_bank.bin]` (sparse, byte 0 = LBA 0), verify with `sd_rows_card.py verify ROWS OUT.img`.
Physical card (whole disk id from `diskutil list external physical`; unmount first): `sudo python3 sd_rows_card.py device ROWS /dev/rdiskN --yes [--bank BANK]`, then `sudo python3 sd_rows_card.py verify ROWS /dev/rdiskN`. Writes only the bank/rows sectors; a card holding the SC64 ExFAT partition keeps its filesystem only if those LBAs are outside it, so use a card dedicated to this layout.
