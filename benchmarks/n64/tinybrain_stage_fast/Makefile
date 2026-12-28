N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
LIBDRAGON_PREVIEW = 0
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk

N64_ROM_TITLE = "T64 SD Stage FAST"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE =
WRAPS = disk_initialize disk_status disk_read disk_write disk_ioctl \
        cart_card_wr_dram cart_card_wr_cart debug_assert_func_f
LDFLAGS += $(addprefix --wrap=,$(WRAPS))
OBJECTS = obj/main.o obj/status.o obj/sc64aux.o obj/crash_recovery.o

tinybrain_stage_fast.z64: obj/tinybrain_stage_fast.elf
obj/tinybrain_stage_fast.elf: $(OBJECTS)

.PHONY: stream host
stream:
	$(N64_CC) $(N64_CFLAGS) -DT64_BUILD_SHA=\"$(BUILD_SHA)\" \
	  -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS -x c -c - -o $(OBJECT)

host:
	clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
	  -fno-sanitize-recover=all -x c - -o obj/test_stage_fast
	./obj/test_stage_fast
