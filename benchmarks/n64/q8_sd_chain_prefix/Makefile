# build.sh invokes each recipe with one input on stdin, locally or over SSH.
.DEFAULT_GOAL := all
.PHONY: all
all:
	./build.sh

N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
BUILD_DIR := obj
SOURCE_DIR := obj
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE := "T64 Q8 Chain Prefix"
N64_ROM_SAVETYPE :=
ROM := q8_sd_chain_prefix
T64_BUILD_SHA ?= sdchainpin27
DEFS := -DSDOV_RSP -DSDOV_RSP_LOOKAHEAD -DSDOV_RSP_CACHE -DSDOV_DUO -DSDOV_SLICE \
        -DSDOV_GATED -DSDOV_GATED_LOOK -DSDOV_CHAIN -DSDOV_CHAIN_SLOTS -DSDOV_CHAIN_TILE \
        -DSDOV_CHAIN_PARTITION -DSDOV_CHAIN_RESIDENT
MATH := -fno-fast-math -ffp-contract=off
SAN ?= -fsanitize=address,undefined -fno-sanitize-recover=all
HOST_CC ?= cc
RSPASFLAGS := $(N64_RSPASFLAGS)
GCC = $(N64_CC) $(filter-out -ffast-math,$(N64_CFLAGS)) -DT64_BUILD_SHA=\"$(T64_BUILD_SHA)\"

.PHONY: host guest crash_recovery sc64aux t64_status_romfs check
host:
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror $(SAN) $(MATH) $(DEFS) -x c - -o obj/$(ROM)_host -lm
	obj/$(ROM)_host obj/payload.bin >host.log
	cat host.log
guest:
	$(GCC) $(MATH) -fno-ipa-icf -DSDOV_EXTENT -DSDOV_WINDOW $(DEFS) -x c -c - -o obj/$(ROM).o
crash_recovery sc64aux:
	$(N64_CC) $(N64_CFLAGS) -x c -c - -o obj/$@.o
t64_status_romfs:
	$(N64_CC) $(N64_CFLAGS) -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS -x c -c - -o obj/$@.o

# The supplemental linker script is also a stream from the accepted commit.
$(ROM).z64: N64_LDFLAGS := -T/dev/stdin --defsym=q8_alias_distance=0x10000 --defsym=q8_clear_index=0x1400 $(N64_LDFLAGS)
obj/$(ROM).elf: LDFLAGS += --wrap=debug_assert_func_f
obj/$(ROM).elf: obj/$(ROM).o obj/crash_recovery.o obj/sc64aux.o obj/t64_status_romfs.o \
                obj/rsp_wfmt_q8_pre.o obj/rsp_q8_resident.o
$(ROM).z64: obj/$(ROM).elf obj/payload.bin
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o obj/ -c 0 $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym --offset 389120 obj/payload.bin
check:
	$(N64_OBJDUMP) -d obj/$(ROM).elf >cpu.lst
	$(N64_OBJDUMP) -d obj/rsp_q8_resident.elf >rsp.lst
	$(N64_GCCPREFIX_TRIPLET)nm -n -S obj/$(ROM).elf >cpu.nm
	python3 - $(N64_OBJDUMP) obj/$(ROM).elf >linked.json
	cat linked.json
