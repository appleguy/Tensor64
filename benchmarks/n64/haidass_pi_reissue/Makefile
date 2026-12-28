.DEFAULT_GOAL := all
.PHONY: all host guest batch embed status sc64aux crash_recovery
all:
	bash build.sh
N64_INST := /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
BUILD_DIR := obj
SOURCE_DIR := obj
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE := "T64 Haidass PI"
N64_ROM_SAVETYPE :=
N64_ROM_ELFCOMPRESS := 0
CC_READ = $(N64_CC) $(N64_CFLAGS) -fno-fast-math -ffp-contract=off -x c -c -
host:
	cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -x c - -o obj/host
	obj/host
guest sc64aux crash_recovery:
	$(CC_READ) -o obj/$@.o
status:
	$(CC_READ) -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS -o obj/status.o
batch:
	$(N64_CC) $(N64_RSPASFLAGS) -L$(N64_LIBDIR) -nostartfiles -Wl,-Trsp.ld -Wl,--gc-sections -Wl,-Map=obj/rsp_scaled_i4.map -o obj/rsp_scaled_i4.elf -x assembler-with-cpp -
	$(N64_OBJCOPY) -O binary -j .text obj/rsp_scaled_i4.elf obj/batch.text
	$(N64_OBJCOPY) -O binary -j .data obj/rsp_scaled_i4.elf obj/batch.data
	$(N64_OBJDUMP) -dz obj/rsp_scaled_i4.elf >obj/rsp.lst
	$(N64_SIZE) -G obj/rsp_scaled_i4.elf
	zhash obj/batch.text obj/batch.data
embed:
	$(N64_CC) $(N64_CFLAGS) -x assembler-with-cpp -c -o obj/embed.o -
obj/haidass_pi_reissue.elf: LDFLAGS += --wrap=debug_assert_func_f
obj/haidass_pi_reissue.elf: obj/guest.o obj/embed.o obj/sc64aux.o obj/crash_recovery.o obj/status.o
haidass_pi_reissue.z64: obj/haidass_pi_reissue.elf
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o obj -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym --align 524288 obj/carrier.bin
	$(N64_OBJDUMP) -d $< >obj/cpu.lst
	$(N64_GCCPREFIX_TRIPLET)nm -n -S $< >obj/cpu.nm
	$(N64_GCCPREFIX_TRIPLET)readelf -l -S $< >obj/elf-layout.log
	zhash $@ obj/carrier.bin
	wc -c $@
# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.203
