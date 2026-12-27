# build.sh supplies each input on stdin. The installed SDK assembles the
# microcode and links the guest using the mixed benchmark's fixed slot arena.
.DEFAULT_GOAL := all
.PHONY: all host guest status sc64aux crash_recovery
all:
	./build.sh

N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
SOURCE_DIR := obj
BUILD_DIR := obj
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE := "T64 Q8 PI SD Banks"
N64_ROM_SAVETYPE :=
T64_BUILD_SHA ?= q8banks27
HOST_CC ?= cc
MATH := -fno-fast-math -ffp-contract=off
DEFS := -DQ8_PREINTERLEAVED -DQ8_REDUCE -DQ8_REDUCE_PADDED -DQ8_REDUCE_BREAK \
        -DQ8_PI_PIPE -DQ8_PI_PIPE_DENSE -DQ8_PI_PIPE_CHECKPOINT -DQ8_PI_PIPE_PERIOD \
        -DQ8_PI_PIPE_TILE -DQ8_PI_PIPE_TILE_LEAN -DQ8_PI_PIPE_SD_MIXED
RSPASFLAGS := $(N64_RSPASFLAGS)
CROSS = $(N64_CC) $(filter-out -ffast-math,$(N64_CFLAGS)) $(MATH) -DT64_BUILD_SHA=\"$(T64_BUILD_SHA)\"

host:
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror $(MATH) -fsanitize=address,undefined \
	    -fno-sanitize-recover=all $(DEFS) -x c - -o obj/q8_pi_sd_banks_host -lm
	obj/q8_pi_sd_banks_host >host.log
	tail -3 host.log
guest:
	$(CROSS) $(DEFS) -DQ8_PI_PIPE_TUNED -DQ8_PI_PIPE_TILE_CLEAR -x c -c - -o obj/q8_pi_sd_banks.o
sc64aux crash_recovery:
	$(CROSS) -x c -c - -o obj/$@.o
status:
	$(CROSS) -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS -x c -c - -o obj/t64_status_romfs_text.o

obj/banks.ld: $(N64_LIBDIR)/n64.ld
	awk '/^[[:space:]]*\.text 0x80000400/ { \
	    print "    .q8_pi_slots 0x8002f000 (NOLOAD) : { KEEP(*(.q8_pi_slots)) } :NONE"; \
	    print "    ASSERT(SIZEOF(.q8_pi_slots) == 0x35000, \"mixed PI slot geometry changed\")"; \
	} { gsub(/0x80000400/, "0x80064000"); print }' $< >$@

# stdin is the accepted q8_pi_tile_clear.ld INSERT script.
# The larger plan adds 0xa0 bytes before the reducer. Keep it at 0x8009e3e0.
q8_pi_sd_banks.z64: N64_LDFLAGS := --defsym=q8_pi_reduce_gap=0x540 -T/dev/stdin $(subst -Tn64.ld,-Tobj/banks.ld,$(N64_LDFLAGS))
obj/q8_pi_sd_banks.elf: LDFLAGS += --wrap=debug_assert_func_f
obj/q8_pi_sd_banks.elf: obj/q8_pi_sd_banks.o obj/rsp_wfmt_q8_block.o obj/rsp_wfmt_q8_pre.o \
                        obj/sc64aux.o obj/crash_recovery.o obj/t64_status_romfs_text.o obj/banks.ld
q8_pi_sd_banks.z64: obj/q8_pi_sd_banks.elf obj/q8_pi_pipe_period.bin
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o obj -c 0 $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym --offset 520192 obj/q8_pi_pipe_period.bin
	$(N64_OBJDUMP) -d $< >cpu.lst
	$(N64_GCCPREFIX_TRIPLET)nm -n -S $< >cpu.nm
	$(N64_GCCPREFIX_TRIPLET)readelf -l -S $< >elf-layout.log
	$(N64_OBJDUMP) -d obj/rsp_wfmt_q8_pre.elf >rsp.lst
