N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
LIBDRAGON_PREVIEW = 0
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk

N64_ROM_TITLE = "T64 Native Affine"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE =
tinybrain_affine_native.z64: obj/tinybrain_affine_native.elf
obj/tinybrain_affine_native.elf: obj/guest.o obj/embed.o

.PHONY: native embed guest host
native:
	$(N64_CC) $(N64_RSPASFLAGS) -L$(N64_LIBDIR) -nostartfiles -Wl,-Trsp.ld -o obj/native.elf -x assembler-with-cpp -
	$(N64_OBJCOPY) -O binary -j .text obj/native.elf obj/native.bin
	$(N64_OBJDUMP) -dz obj/native.elf > obj/native.lst
embed:
	$(N64_CC) $(N64_CFLAGS) -x assembler-with-cpp -c -o obj/embed.o -
guest:
	$(N64_CC) $(N64_CFLAGS) -O3 -fno-fast-math -ffp-contract=off -x c -c - -o obj/guest.o
host:
	clang -std=c11 -g -O1 -Wall -Wextra -Werror -Wno-unused-function -fno-fast-math -ffp-contract=off \
	    -fsanitize=address,undefined -fno-sanitize-recover=all -x c - -lm -o obj/host
	./obj/host
