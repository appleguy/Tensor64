ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
.DEFAULT_GOAL := all

BUILD_DIR ?= obj
PROJECT_ROOT ?= ../../..
SOURCE_DIR = $(PROJECT_ROOT)/benchmarks/n64/pebble25_demo

# Cartridge pack and demo text, produced on the Mac by
# scripts/build_pebble_pack.py and scripts/build_pebble_demo_assets.py.
PEBBLE_PACK ?= /Volumes/NVM/Tensor64-Private/working/pebble25-pack/w6g64.t64p
PEBBLE_PROMPTS ?= $(BUILD_DIR)/assets/prompts.bin
PEBBLE_VOCAB ?= $(BUILD_DIR)/assets/vocab.bin
PEBBLE_GEN ?= 20
# 0 = greedy argmax (original); 1 = pb_sample (rep penalty + top-k + temperature)
PEBBLE_SAMPLING ?= 0
# 1 = also log to the emulator ISViewer channel (ares runs); default builds unchanged
PEBBLE_EMU_LOG ?= 0
ROM_BUILD_ID ?= missing

N64_ROM_ELFCOMPRESS = 0
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
CFLAGS += -I$(SOURCE_DIR) -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off \
          -DT64_GUEST=1 -DPEBBLE_GEN_TOKENS=$(PEBBLE_GEN) -DPEBBLE_SAMPLING=$(PEBBLE_SAMPLING) -DPEBBLE_EMU_LOG=$(PEBBLE_EMU_LOG) \
          -DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"' -DT64_SC64_DEV_RELAUNCH=0 \
          -DT64_FALCON_STATUS_INDICATOR=0 -DT64_BUILD_SHA='"$(ROM_BUILD_ID)"'
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
# libdragon appends -ffast-math; the core's FP32 contract needs IEEE ordered ops.
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

N64_ROM_TITLE = "T64 Pebble 25M demo"

OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/pebble_core.o $(BUILD_DIR)/pebble_ops.o \
       $(BUILD_DIR)/hardware_telemetry.o $(BUILD_DIR)/sc64aux.o \
       $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o

.PHONY: all assets
all: pebble25_demo.z64

pebble25_demo.z64: $(BUILD_DIR)/pebble25_demo.elf $(BUILD_DIR)/pebble25_demo.dfs

$(BUILD_DIR)/pebble25_demo.elf: $(OBJS)

$(BUILD_DIR)/pebble25_demo.dfs: $(BUILD_DIR)/fsroot/pack.t64p $(BUILD_DIR)/fsroot/prompts.bin $(BUILD_DIR)/fsroot/vocab.bin

$(BUILD_DIR)/fsroot/pack.t64p: $(PEBBLE_PACK)
	@mkdir -p $(dir $@)
	cp $< $@

# Regenerate the demo assets if a clean tree has no obj/assets yet.
$(BUILD_DIR)/assets/prompts.bin $(BUILD_DIR)/assets/vocab.bin: $(PROJECT_ROOT)/scripts/build_pebble_demo_assets.py
	@mkdir -p $(BUILD_DIR)/assets
	python3 $< --out $(BUILD_DIR)/assets

$(BUILD_DIR)/fsroot/prompts.bin: $(PEBBLE_PROMPTS)
	@mkdir -p $(dir $@)
	cp $< $@

$(BUILD_DIR)/fsroot/vocab.bin: $(PEBBLE_VOCAB)
	@mkdir -p $(dir $@)
	cp $< $@

$(BUILD_DIR)/hardware_telemetry.o: $(PROJECT_ROOT)/benchmarks/n64/hardware_telemetry.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/t64_status.o: $(PROJECT_ROOT)/benchmarks/n64/common/t64_status.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d)
