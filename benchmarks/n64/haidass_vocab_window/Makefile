.DEFAULT_GOAL := all
.PHONY: all host guest w8 embed status sc64aux crash_recovery
all:
	bash build.sh
N64_INST := /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
BUILD_DIR := obj
SOURCE_DIR := obj
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE := "T64 Haidass Vocab"
N64_ROM_SAVETYPE :=
N64_ROM_ELFCOMPRESS := 0
CC_READ = $(N64_CC) $(N64_CFLAGS) -mfix4300 -fno-fast-math -ffp-contract=off -x c -c -
host:
	cc -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all -x c - -o obj/host
	obj/host
guest sc64aux crash_recovery:
	$(CC_READ) -o obj/$@.o
status:
	$(CC_READ) -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS -o obj/status.o
w8:
	$(N64_CC) $(N64_RSPASFLAGS) -L$(N64_LIBDIR) -nostartfiles -Wl,-Trsp.ld -Wl,--gc-sections -Wl,-Map=obj/w8.map -o obj/w8.elf -x assembler-with-cpp -
	$(N64_OBJCOPY) -O binary -j .text obj/w8.elf obj/w8.text
	$(N64_OBJCOPY) -O binary -j .data obj/w8.elf obj/w8.data
	$(N64_OBJDUMP) -dz obj/w8.elf >obj/rsp.lst
	$(N64_SIZE) -G obj/w8.elf
	zhash obj/w8.text obj/w8.data
embed:
	$(N64_CC) $(N64_CFLAGS) -x assembler-with-cpp -c -o obj/embed.o -
obj/haidass_vocab_window.elf: LDFLAGS += --wrap=debug_assert_func_f
obj/haidass_vocab_window.elf: obj/guest.o obj/embed.o obj/sc64aux.o obj/crash_recovery.o obj/status.o
haidass_vocab_window.z64: obj/haidass_vocab_window.elf
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o obj -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym --align 524288 obj/carrier.bin
	$(N64_OBJDUMP) -d --disassemble-zeroes $< >obj/cpu-full.lst
	$(N64_GCCPREFIX_TRIPLET)nm -n -S $< >obj/cpu.nm
	$(N64_GCCPREFIX_TRIPLET)readelf -l -S $< >obj/elf-layout.log
	zhash $@ obj/carrier.bin
	wc -c $@
