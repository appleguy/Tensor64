ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
ifeq ($(strip $(X5V4_F)),)
$(error Set X5V4_F=1024 or 1344)
endif
.DEFAULT_GOAL := all
BUILD_DIR ?= obj
PROJECT_ROOT ?= ../../..
SOURCE_DIR = $(PROJECT_ROOT)/benchmarks/n64/e2e_decoder_v1
ROM_BUILD_ID ?= missing
N64_ROM_ELFCOMPRESS = 0
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
CFLAGS += -I$(SOURCE_DIR) -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off -DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"' -DT64_SC64_DEV_RELAUNCH=0 -DT64_FALCON_STATUS_INDICATOR=0 -DE_F_CFG=$(X5V4_F) -DE_LOOPS_CFG=4 -DX5V4_RDRAM_LIMIT=$(X5V4_RDRAM_LIMIT) -DW7_LATCH_IN_WINDOW_ERRORS=1
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
N64_ROM_TITLE = "Tensor64 X5 v4 F$(X5V4_F)"
DFS_FILES = x5_resident.bin x5g3_core_a.bin x5g3_core_b.bin x5g3_core_c.bin engram_proj.bin prompts.bin
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/e2e_core.o $(BUILD_DIR)/hardware_telemetry.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o $(BUILD_DIR)/rsp_scaled_i4.o $(BUILD_DIR)/rsp_attention_kv.o
.PHONY: all
all: e2e_decoder_v1.z64
e2e_decoder_v1.z64: $(BUILD_DIR)/e2e_decoder_v1.elf $(BUILD_DIR)/e2e_decoder_v1.dfs
$(BUILD_DIR)/e2e_decoder_v1.elf: $(OBJS)
$(BUILD_DIR)/e2e_decoder_v1.dfs: $(addprefix $(BUILD_DIR)/fsroot/,$(DFS_FILES))
$(BUILD_DIR)/hardware_telemetry.o: $(PROJECT_ROOT)/benchmarks/n64/hardware_telemetry.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/t64_status.o: $(PROJECT_ROOT)/benchmarks/n64/common/t64_status.c $(PROJECT_ROOT)/benchmarks/n64/common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d)
