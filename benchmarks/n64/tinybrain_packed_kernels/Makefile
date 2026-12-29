N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk

N64_ROM_TITLE = "T64 Packed Kernels"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE =
DONOR = /Volumes/NVM/T64-build/v6-consumer-v1-20261227/obj
STRIP = /Volumes/NVM/T64-build/v6-head-signed-stream-20261228/obj/strip.bin
tinybrain_packed_kernels.z64: obj/tinybrain_packed_kernels.elf
obj/tinybrain_packed_kernels.elf: obj/kernels.o obj/check.o obj/embed.o

.PHONY: kernels check embed host audit
kernels:
	$(N64_CC) $(N64_CFLAGS) -DTB_PK_ENABLE_STRIP -O3 -fno-fast-math -ffp-contract=off -x c -c - -o obj/kernels.o
check:
	$(N64_CC) $(N64_CFLAGS) -DTB_PK_ENABLE_STRIP -O3 -fno-fast-math -ffp-contract=off -x c -c - -o obj/check.o
embed:
	$(N64_CC) $(N64_CFLAGS) -DTB_PK_ENABLE_STRIP -DTB_PK_STRIP_BIN='"$(STRIP)"' -DTB_PK_Q4_BIN='"$(DONOR)/q4.bin"' -DTB_PK_Q6_BIN='"$(DONOR)/q6.bin"' -x assembler-with-cpp -c - -o obj/embed.o
host:
	clang -std=c11 -g -O2 -Wall -Wextra -Werror -Wno-unused-function -fno-fast-math -ffp-contract=off \
	    -fsanitize=address,undefined -fno-sanitize-recover=all -x c - -lm -o obj/host
	./obj/host
audit:
	$(N64_OBJDUMP) -d obj/tinybrain_packed_kernels.elf > cpu.lst
	$(N64_GCCPREFIX_TRIPLET)nm -n -S obj/tinybrain_packed_kernels.elf > cpu.nm
	zhash tinybrain_packed_kernels.z64 $(DONOR)/q4.bin $(DONOR)/q6.bin $(STRIP)
