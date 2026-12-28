.DEFAULT_GOAL := all
.PHONY: all host guest sc64aux crash_recovery status
all:
	bash build.sh

# Use the original synthetic payload in place, without regenerating it.
PATTERN ?= ../sc64-joint-service-20261227/obj/pattern.bin
N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
SOURCE_DIR := obj
BUILD_DIR := obj
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE := "T64 PI Location"
N64_ROM_SAVETYPE :=
N64_ROM_ELFCOMPRESS := 0
CC_MIPS = $(N64_CC) $(N64_CFLAGS) -DT64_BUILD_SHA=\"place27\" -x c -c -

host:
	cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
	    -fno-sanitize-recover=all -x c - -o obj/pi_placement_host
	obj/pi_placement_host >host.log
	cat host.log
guest:
	$(CC_MIPS) -o obj/sc64_pi_placement.o
sc64aux crash_recovery:
	$(CC_MIPS) -o obj/$@.o
status:
	$(CC_MIPS) -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS -o obj/t64_status_romfs_text.o

obj/sc64_pi_placement.elf: LDFLAGS += --wrap=debug_assert_func_f
obj/sc64_pi_placement.elf: obj/sc64_pi_placement.o obj/sc64aux.o obj/crash_recovery.o obj/t64_status_romfs_text.o
sc64_pi_placement.z64: obj/sc64_pi_placement.elf $(PATTERN)
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o obj -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym --offset 520192 $(PATTERN)
	$(N64_OBJDUMP) -d $< >cpu.lst
	$(N64_GCCPREFIX_TRIPLET)nm -n -S $< >cpu.nm
	$(N64_GCCPREFIX_TRIPLET)readelf -l -S $< >elf-layout.log
