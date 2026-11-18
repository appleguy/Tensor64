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
CFLAGS += -I$(SOURCE_DIR) -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off -DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"' -DT64_SC64_DEV_RELAUNCH=0 -DT64_FALCON_STATUS_INDICATOR=0 $(E2E_SHAPE_CFLAGS)
include $(N64_INST)/include/n64.mk
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f
# libdragon appends -ffast-math; the core's FP32 contract needs IEEE ordered ops.
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
RSPASFLAGS += $(E2E_RSP_FLAGS)
N64_RSPASFLAGS += $(E2E_RSP_FLAGS)
N64_ROM_TITLE = "T64 E2E Decoder v1"
# The build script stages Sol's resident_block_rsp_v2 *.S overlays unmodified next to these sources.
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/e2e_core.o $(BUILD_DIR)/hardware_telemetry.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o $(BUILD_DIR)/rsp_scaled_i4.o $(BUILD_DIR)/rsp_attention_kv.o
.PHONY: all
all: e2e_decoder_v1.z64
e2e_decoder_v1.z64: $(BUILD_DIR)/e2e_decoder_v1.elf $(BUILD_DIR)/e2e_decoder_v1.dfs
$(BUILD_DIR)/e2e_decoder_v1.elf: $(OBJS)
$(BUILD_DIR)/e2e_decoder_v1.dfs: $(BUILD_DIR)/fsroot/weights.bin $(BUILD_DIR)/fsroot/prompts.bin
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
