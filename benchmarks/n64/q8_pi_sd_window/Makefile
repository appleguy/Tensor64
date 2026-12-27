.DEFAULT_GOAL := all
.PHONY: all host guest status sc64aux crash_recovery
all:
	./build.sh

N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
SOURCE_DIR := obj
BUILD_DIR := obj
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE := "T64 Q8 PI SD Window"
N64_ROM_SAVETYPE :=
T64_BUILD_SHA ?= q8win27
CROSS = $(N64_CC) $(N64_CFLAGS) -DT64_BUILD_SHA=\"$(T64_BUILD_SHA)\"

host:
	cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
	    -fno-sanitize-recover=all -x c - -o obj/q8_pi_sd_window_host
	obj/q8_pi_sd_window_host >host.log
	cat host.log
guest:
	$(CROSS) -x c -c - -o obj/q8_pi_sd_window.o
sc64aux crash_recovery:
	$(CROSS) -x c -c - -o obj/$@.o
status:
	$(CROSS) -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS -x c -c - -o obj/t64_status_romfs_text.o

obj/q8_pi_sd_window.elf: LDFLAGS += --wrap=debug_assert_func_f
obj/q8_pi_sd_window.elf: obj/q8_pi_sd_window.o obj/sc64aux.o obj/crash_recovery.o obj/t64_status_romfs_text.o
q8_pi_sd_window.z64: obj/q8_pi_sd_window.elf obj/q8_pi_pipe_period.bin
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o obj -c 0 $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym --offset 520192 obj/q8_pi_pipe_period.bin
	$(N64_OBJDUMP) -d $< >cpu.lst
	$(N64_GCCPREFIX_TRIPLET)nm -n -S $< >cpu.nm
	$(N64_GCCPREFIX_TRIPLET)readelf -l -S $< >elf-layout.log
