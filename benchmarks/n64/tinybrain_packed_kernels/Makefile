N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk

N64_ROM_TITLE = "T64 Packed Kernels"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE =
DONOR = /Volumes/NVM/T64-build/v6-consumer-v1-20261227/obj
STRIP = /Volumes/NVM/T64-build/v6-head-signed-stream-20261228/obj/strip.bin
VALUE = /Volumes/NVM/T64-build/v6-value-a12-20261228/obj/value_ucode.bin
FEATURES = -DTB_PK_ENABLE_STRIP -DTB_PK_ENABLE_Q8
tinybrain_packed_kernels.z64: obj/tinybrain_packed_kernels.elf
obj/tinybrain_packed_kernels.elf: LDFLAGS += --wrap=debug_assert_func_f
obj/tinybrain_packed_kernels.elf: obj/kernels.o obj/check.o obj/embed.o obj/sc64aux.o obj/crash_recovery.o obj/t64_status.o

.PHONY: kernels check embed host host-base audit sc64aux crash_recovery status
sc64aux crash_recovery:
	$(N64_CC) $(N64_CFLAGS) -x c -c - -o obj/$@.o
status:
	$(N64_CC) $(N64_CFLAGS) -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS -x c -c - -o obj/t64_status.o
kernels:
	$(N64_CC) $(N64_CFLAGS) $(FEATURES) -O3 -fno-fast-math -ffp-contract=off -x c -c - -o obj/kernels.o
check:
	$(N64_CC) $(N64_CFLAGS) $(FEATURES) -O3 -fno-fast-math -ffp-contract=off -x c -c - -o obj/check.o
embed:
	$(N64_CC) $(N64_CFLAGS) $(FEATURES) -DTB_PK_Q8_BIN='"$(VALUE)"' -DTB_PK_STRIP_BIN='"$(STRIP)"' -DTB_PK_Q4_BIN='"$(DONOR)/q4.bin"' -DTB_PK_Q6_BIN='"$(DONOR)/q6.bin"' -x assembler-with-cpp -c - -o obj/embed.o
host: EXTRA_FLAGS = -DTB_PK_ENABLE_Q8
host host-base:
	clang -std=c11 -g -O2 $(EXTRA_FLAGS) -Wall -Wextra -Werror -Wno-unused-function -fno-fast-math -ffp-contract=off \
	    -fsanitize=address,undefined -fno-sanitize-recover=all -x c - -lm -o obj/$@
	./obj/$@
audit:
	$(N64_OBJDUMP) -d obj/tinybrain_packed_kernels.elf > cpu.lst
	$(N64_GCCPREFIX_TRIPLET)nm -n -S obj/tinybrain_packed_kernels.elf > cpu.nm
	zhash tinybrain_packed_kernels.z64 $(DONOR)/q4.bin $(DONOR)/q6.bin $(STRIP) $(VALUE)
