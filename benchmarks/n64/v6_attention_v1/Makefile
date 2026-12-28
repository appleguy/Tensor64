.DEFAULT_GOAL := all
.PHONY: all host guest status sc64aux crash_recovery
all:
	bash build.sh
N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
BUILD_DIR := obj
SOURCE_DIR := obj
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE := "T64 V6 FP16 Attention"
N64_ROM_SAVETYPE :=
N64_ROM_ELFCOMPRESS := 0
STRICT := -O3 -fno-fast-math -ffp-contract=off
CC_MIPS = $(N64_CC) $(N64_CFLAGS) $(STRICT) -x c -c -

host:
	cc -std=c11 $(STRICT) -Wall -Wextra -Werror -fsanitize=address,undefined \
	    -fno-sanitize-recover=all -x c - -lm -o obj/attention_host
	obj/attention_host
guest:
	$(CC_MIPS) -o obj/guest.o
sc64aux crash_recovery:
	$(CC_MIPS) -o obj/$@.o
status:
	$(CC_MIPS) -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS -o obj/t64_status.o

obj/v6_attention_v1.elf: LDFLAGS += --wrap=debug_assert_func_f
obj/v6_attention_v1.elf: obj/guest.o obj/sc64aux.o obj/crash_recovery.o obj/t64_status.o
v6_attention_v1.z64: obj/v6_attention_v1.elf
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o obj -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym
	$(N64_OBJDUMP) -d $< >cpu.lst
	$(N64_GCCPREFIX_TRIPLET)nm -n -S $< >cpu.nm
	$(N64_GCCPREFIX_TRIPLET)readelf -l -S $< >elf-layout.log
