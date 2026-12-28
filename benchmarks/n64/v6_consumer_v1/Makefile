.DEFAULT_GOAL := all
.PHONY: all host guest q4 q6 embed status sc64aux crash_recovery
all:
	bash build.sh
N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
BUILD_DIR := obj
SOURCE_DIR := obj
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE := "T64 V6 Consumer"
N64_ROM_SAVETYPE :=
N64_ROM_ELFCOMPRESS := 0
CC_MIPS = $(N64_CC) $(N64_CFLAGS) -fno-fast-math -ffp-contract=off -x c -c -
host:
	cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined 	    -fno-sanitize-recover=all -fno-fast-math -ffp-contract=off -x c - -o obj/consumer_host
	obj/consumer_host >host.log
	cat host.log
guest:
	$(CC_MIPS) -DN64 -o obj/guest.o
sc64aux crash_recovery:
	$(CC_MIPS) -o obj/$@.o
status:
	$(CC_MIPS) -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS -o obj/t64_status.o
q4 q6:
	$(N64_CC) $(N64_RSPASFLAGS) -L$(N64_LIBDIR) -nostartfiles 	    -Wl,-Trsp.ld -Wl,-Map=obj/$@.map -o obj/$@.elf -x assembler-with-cpp -
	$(N64_OBJCOPY) -O binary -j .text obj/$@.elf obj/$@.bin
	$(N64_OBJDUMP) -dz obj/$@.elf >$@.rsp.lst
	zhash obj/$@.bin
embed:
	$(N64_CC) $(N64_CFLAGS) -x assembler-with-cpp -c -o obj/embed.o -

obj/v6_consumer_v1.elf: LDFLAGS += --wrap=debug_assert_func_f
obj/v6_consumer_v1.elf: obj/guest.o obj/embed.o obj/sc64aux.o obj/crash_recovery.o obj/t64_status.o
v6_consumer_v1.z64: obj/v6_consumer_v1.elf
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o obj -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym
	$(N64_OBJDUMP) -d $< >cpu.lst
	$(N64_GCCPREFIX_TRIPLET)nm -n -S $< >cpu.nm
	$(N64_GCCPREFIX_TRIPLET)readelf -l -S $< >elf-layout.log
	zhash $@
	wc -c $@
