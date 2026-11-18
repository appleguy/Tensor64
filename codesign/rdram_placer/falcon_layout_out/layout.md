# Falcon-H1-Tiny-90M computed memory layout (not physical)

Snapshot: `/Volumes/NVM/models/huggingface/hub/models--tiiuae--Falcon-H1-Tiny-90M-Instruct/snapshots/e6389502a0b12cd8da894b395ba5bf7436873b16/model.safetensors`

Params: 91131072 (embedding/LM head tied, counted once). Context: 64 tokens.

Fixed RDRAM costs: ELF falcon_fp32_rom.elf built 2026-11-17 from benchmarks/n64/falcon_fp32_rom sources with libdragon N64_INST=/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain (text 192144, rodata 63928 incl. abiflags/ctors, data 4616, bss 183656; image 0x80000000..0x8006cbc0)

| plan | tier | tensors | used B | capacity B | headroom B |
| --- | --- | --- | --- | --- | --- |
| a-all-w4-g64 | rdram | 0 | 6788032 | 8388608 | 1600576 |
| a-all-w4-g64 | sc64_sdram | 386 | 50961648 | 67108864 | 16147216 |
| a-all-w4-g64 | sd | 0 | 0 | - | - |

a-all-w4-g64: weights 48610688 B, tokenizer 2350954 B at SC64 SDRAM offset 0, SSM state fp32 (FP32 headroom 1600576 B), ledger PASS_PARTITION_ONLY.

| row | start | end | bytes |
| --- | --- | --- | --- |
| CODE | 0x80000000 | 0x8002f298 | 193176 |
| RODATA | 0x8002f298 | 0x8003ec50 | 63928 |
| DATA | 0x8003ec50 | 0x8003fe58 | 4616 |
| BSS | 0x8003fe58 | 0x8006cbc0 | 183656 |
| KV_CACHE | 0x8006cbc0 | 0x8012cbc0 | 786432 |
| SSM_STATE | 0x8012cbc0 | 0x805acbc0 | 4718592 |
| CONV_STATE | 0x805acbc0 | 0x805ebbc0 | 258048 |
| ACTIVATIONS | 0x805ebbc0 | 0x8064bbc0 | 393216 |
| RSP_BUFFERS | 0x8064bbc0 | 0x8064fbc0 | 16384 |
| FRAMEBUFFER | 0x8064fbc0 | 0x806753c0 | 153600 |
| STACK_RESERVE | 0x806753c0 | 0x806793c0 | 16384 |
| HEAP | 0x806793c0 | 0x80800000 | 1600576 |

| b-mixed-w8-w4-g64 | rdram | 0 | 6788032 | 8388608 | 1600576 |
| b-mixed-w8-w4-g64 | sc64_sdram | 386 | 66696432 | 67108864 | 412432 |
| b-mixed-w8-w4-g64 | sd | 0 | 0 | - | - |

b-mixed-w8-w4-g64: weights 64345472 B, tokenizer 2350954 B at SC64 SDRAM offset 0, SSM state fp32 (FP32 headroom 1600576 B), ledger PASS_PARTITION_ONLY.

| row | start | end | bytes |
| --- | --- | --- | --- |
| CODE | 0x80000000 | 0x8002f298 | 193176 |
| RODATA | 0x8002f298 | 0x8003ec50 | 63928 |
| DATA | 0x8003ec50 | 0x8003fe58 | 4616 |
| BSS | 0x8003fe58 | 0x8006cbc0 | 183656 |
| KV_CACHE | 0x8006cbc0 | 0x8012cbc0 | 786432 |
| SSM_STATE | 0x8012cbc0 | 0x805acbc0 | 4718592 |
| CONV_STATE | 0x805acbc0 | 0x805ebbc0 | 258048 |
| ACTIVATIONS | 0x805ebbc0 | 0x8064bbc0 | 393216 |
| RSP_BUFFERS | 0x8064bbc0 | 0x8064fbc0 | 16384 |
| FRAMEBUFFER | 0x8064fbc0 | 0x806753c0 | 153600 |
| STACK_RESERVE | 0x806753c0 | 0x806793c0 | 16384 |
| HEAP | 0x806793c0 | 0x80800000 | 1600576 |

| c-w8-g64-sd-overflow | rdram | 0 | 7050176 | 8388608 | 1338432 |
| c-w8-g64-sd-overflow | sc64_sdram | 288 | 67108464 | 67108864 | 400 |
| c-w8-g64-sd-overflow | sd | 98 | 29353472 | - | - |

c-w8-g64-sd-overflow: weights 94109056 B, tokenizer 2350954 B at SC64 SDRAM offset 0, SSM state fp32 (FP32 headroom 1338432 B), ledger PASS_PARTITION_ONLY.

| row | start | end | bytes |
| --- | --- | --- | --- |
| CODE | 0x80000000 | 0x8002f298 | 193176 |
| RODATA | 0x8002f298 | 0x8003ec50 | 63928 |
| DATA | 0x8003ec50 | 0x8003fe58 | 4616 |
| BSS | 0x8003fe58 | 0x8006cbc0 | 183656 |
| KV_CACHE | 0x8006cbc0 | 0x8012cbc0 | 786432 |
| SSM_STATE | 0x8012cbc0 | 0x805acbc0 | 4718592 |
| CONV_STATE | 0x805acbc0 | 0x805ebbc0 | 258048 |
| ACTIVATIONS | 0x805ebbc0 | 0x8064bbc0 | 393216 |
| WEIGHT_STAGING | 0x8064bbc0 | 0x8068bbc0 | 262144 |
| RSP_BUFFERS | 0x8068bbc0 | 0x8068fbc0 | 16384 |
| FRAMEBUFFER | 0x8068fbc0 | 0x806b53c0 | 153600 |
| STACK_RESERVE | 0x806b53c0 | 0x806b93c0 | 16384 |
| HEAP | 0x806b93c0 | 0x80800000 | 1338432 |

Every number is a computed layout reservation, not a physical measurement.
