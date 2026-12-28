.DEFAULT_GOAL := all
.PHONY: all host guest overlay status sc64aux crash_recovery
all:
	bash build.sh
N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
BUILD_DIR := obj
SOURCE_DIR := obj
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE := "T64 SOL5 Submit"
N64_ROM_SAVETYPE :=
N64_ROM_ELFCOMPRESS := 0
CC_MIPS = $(N64_CC) $(N64_CFLAGS) -fno-fast-math -ffp-contract=off -DT64_BUILD_SHA=\"sol5sub27\" -x c -c -
host:
	cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
	    -fno-sanitize-recover=all -fno-fast-math -ffp-contract=off -x c - -o obj/submit_host
	obj/submit_host >host.log
	cat host.log
guest:
	$(CC_MIPS) -o obj/guest.o
sc64aux crash_recovery:
	$(CC_MIPS) -o obj/$@.o
status:
	$(CC_MIPS) -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS -o obj/t64_status.o

# n64.mk overlay packaging, with the approved assembly arriving on stdin.
overlay:
	$(N64_CC) $(N64_RSPASFLAGS) -L$(N64_LIBDIR) -nostartfiles \
	    -Wl,-Trsp.ld -Wl,--gc-sections -Wl,-Map=obj/rsp.map -o obj/rsp.elf -x assembler-with-cpp -
	$(N64_OBJCOPY) -O binary -j .text obj/rsp.elf obj/rsp_text.bin
	$(N64_OBJCOPY) -O binary -j .data obj/rsp.elf obj/rsp_data.bin
	$(N64_OBJCOPY) -I binary -O elf32-bigmips -B mips4300 \
	    --redefine-sym _binary_obj_rsp_text_bin_start=rsp_sol5_submit_text_start \
	    --redefine-sym _binary_obj_rsp_text_bin_end=rsp_sol5_submit_text_end \
	    --redefine-sym _binary_obj_rsp_text_bin_size=rsp_sol5_submit_text_size \
	    --set-section-alignment .data=8 --rename-section .text=.data obj/rsp_text.bin obj/rsp_text.o
	$(N64_OBJCOPY) -I binary -O elf32-bigmips -B mips4300 \
	    --redefine-sym _binary_obj_rsp_data_bin_start=rsp_sol5_submit_data_start \
	    --redefine-sym _binary_obj_rsp_data_bin_end=rsp_sol5_submit_data_end \
	    --redefine-sym _binary_obj_rsp_data_bin_size=rsp_sol5_submit_data_size \
	    --set-section-alignment .data=8 --rename-section .text=.data obj/rsp_data.bin obj/rsp_data.o
	$(N64_LD) -relocatable obj/rsp_text.o obj/rsp_data.o -o obj/rsp_sol5_submit.o
	$(N64_GCCPREFIX_TRIPLET)readelf -l -S -sW obj/rsp.elf >rsp-layout.log

obj/sol5_submit_v1.elf: LDFLAGS += --wrap=debug_assert_func_f
obj/sol5_submit_v1.elf: obj/guest.o obj/rsp_sol5_submit.o obj/sc64aux.o obj/crash_recovery.o obj/t64_status.o
sol5_submit_v1.z64: obj/sol5_submit_v1.elf
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o obj -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym
	$(N64_OBJDUMP) -d $< >cpu.lst
	$(N64_GCCPREFIX_TRIPLET)nm -n -S $< >cpu.nm
	$(N64_GCCPREFIX_TRIPLET)readelf -l -S $< >elf-layout.log
