ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST explicitly to installed toolchain)
endif
.DEFAULT_GOAL := all
ROOT := ../../..
SOURCE_DIR := .
BUILD_DIR ?= sol7_build_link
N64_ROM_TITLE = "SOL7A Raw Affine"
N64_ROM_ELFCOMPRESS = 0
CFLAGS += -I$(SOURCE_DIR) -I$(ROOT)/benchmarks/n64 -O2 -DT64_SC64_DEV_RELAUNCH=0
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
OBJS = $(BUILD_DIR)/sol7a_guest_main.o $(BUILD_DIR)/sol7_layout.o $(BUILD_DIR)/sol7a_tile_adapter.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/rsp_sol7a_affine_raw_tile.o
.PHONY: all
all: $(BUILD_DIR)/sol7a_guest.z64
$(BUILD_DIR)/sol7a_guest.z64: $(BUILD_DIR)/sol7a_guest.elf
	@echo "    [SOL7A Z64] $@"
	$(N64_SYM) $< $<.sym
	cp $< $<.stripped
	$(N64_STRIP) -s $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym --align 8
$(BUILD_DIR)/sol7a_guest.elf: $(OBJS)
$(BUILD_DIR)/crash_recovery.o: $(ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: $(ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/t64_status.o: $(ROOT)/benchmarks/n64/common/t64_status.c $(ROOT)/benchmarks/n64/common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d)
