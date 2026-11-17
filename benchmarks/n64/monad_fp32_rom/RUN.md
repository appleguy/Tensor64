# Monad FP32 full-context ROM

## Build

From the Tensor64 repository root:

```sh
export N64_INST="$HOME/.local/share/n64-toolchain"
export PATH="$N64_INST/bin:$PATH"
make -C benchmarks/n64/monad_fp32_rom
```

The output is `benchmarks/n64/monad_fp32_rom/monad_fp32_rom.z64`. The ROM keeps
the first 1 MiB of SC64 SDRAM clear for its image/runtime; the full FP32 KV arena
is `[0x10100000, 0x11480000)` (20,447,232 B). Usable cart SDRAM ends at
`0x13FE0000`; the final 128 KiB is SC64 USB staging. The ROM enables SC64
`ROM_WRITE_ENABLE` for PI KV writes and restores the prior setting at exit.
Boot self-test output prints each region and the 4 KiB probe range.

## SD bank (copy before boot)

The ROM reads the exact published BF16 bank from raw SD sectors starting at
LBA 9,600,000; do not put the bank in the ROM image. The source bank is
`/Volumes/NVM/Tensor64-Private/working/monad57m/monad57m-bf16-be.bin` (113,312,256 B).
If it is missing, regenerate it from the checkpoint:

```sh
python3 benchmarks/n64/monad57m/write_fp32_bank.py \
  /Volumes/NVM/Tensor64-Private/working/monad57m/model.safetensors \
  /Volumes/NVM/Tensor64-Private/working/monad57m/monad57m-bf16-be.bin
```

With the SC64 connected over USB and no other SC64 session active, write and
verify only the bank sectors (the helper reads back and SHA-256 checks them):

```sh
python3 benchmarks/n64/g3_champ16k_runtime_v1/sd_rows_card.py usb-bank \
  /Volumes/NVM/Tensor64-Private/working/monad57m/monad57m-bf16-be.bin \
  --bank /Volumes/NVM/Tensor64-Private/working/monad57m/monad57m-bf16-be.bin \
  --bank-lba 9600000 --bank-bytes 113312256 --yes
```

This raw-sector bank occupies LBAs 9,600,000–9,821,312. Checkpoint scratch
starts at LBA 9,900,000 and is separate. No SD filesystem formatting is needed.

## Console comparison

The full-context host rows are
`benchmarks/n64/monad57m/fp32_host_expected.txt`; their token IDs correspond to
`fp32_expected.json`. The Console lane can use:

```sh
python3 benchmarks/n64/run_monad_fp32_physical.py \
  --rom benchmarks/n64/monad_fp32_rom/monad_fp32_rom.z64 \
  --expected benchmarks/n64/monad57m/fp32_host_expected.txt \
  --output /Volumes/NVM/Tensor64-Private/results/monad_fp32_full_context_20261117T215433Z
```
