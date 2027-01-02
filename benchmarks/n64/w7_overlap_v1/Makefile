ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
.DEFAULT_GOAL := all
BUILD_DIR ?= obj
PROJECT_ROOT ?= ../../..
SOURCE_DIR = $(PROJECT_ROOT)/benchmarks/n64/e2e_decoder_v1
ROM_BUILD_ID ?= missing
N64_ROM_ELFCOMPRESS = 0
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
CFLAGS += -I$(SOURCE_DIR) -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off -DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"' -DT64_SC64_DEV_RELAUNCH=0 -DT64_FALCON_STATUS_INDICATOR=0 -DE_F_CFG=1024 -DE_LOOPS_CFG=4
include $(N64_INST)/include/n64.mk
PWD0_REQUIRE_ARM := 1
include $(PROJECT_ROOT)/benchmarks/n64/pi_pwd0.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
ifeq ($(W7_ROM),a)
N64_ROM_TITLE = "Tensor64 W7 overlap A"
DFS_FILES = weights.bin weights_p2.bin weights_p3.bin prompts.bin
else ifeq ($(W7_ROM),b)
N64_ROM_TITLE = "Tensor64 W7 overlap B"
DFS_FILES = x5_resident.bin x5g3_core_a.bin x5g3_core_b.bin x5g3_core_c.bin prompts.bin
CFLAGS += -DW7_LATCH_IN_WINDOW_ERRORS=1
else
$(error Set W7_ROM=a or W7_ROM=b)
endif
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/e2e_core.o $(BUILD_DIR)/hardware_telemetry.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/rsp_scaled_i4.o $(BUILD_DIR)/rsp_attention_kv.o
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
-include $(wildcard $(BUILD_DIR)/*.d)
