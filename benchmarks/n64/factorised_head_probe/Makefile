N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST

.DEFAULT_GOAL := all
BUILD_DIR ?= obj
OUT_DIR ?= /Volumes/NVM/Tensor64-Private/working/factorised_head_probe/build
PROJECT_ROOT ?= ../../..
SOURCE_DIR = $(PROJECT_ROOT)/benchmarks/n64/kernels
ROM_BUILD_ID ?= factorised_head_probe_v2
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 Factorised Head Probe"

CFLAGS += -I$(SOURCE_DIR) -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off \
          -DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"' -DT64_SC64_DEV_RELAUNCH=0 -DT64_FALCON_STATUS_INDICATOR=0

include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

OBJS = $(BUILD_DIR)/main.o \
       $(BUILD_DIR)/utils.o \
       $(BUILD_DIR)/sc64aux.o \
       $(BUILD_DIR)/crash_recovery.o \
       $(BUILD_DIR)/rsp_scaled_i4.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all
all: factorised_head_probe.z64

factorised_head_probe.z64: $(BUILD_DIR)/factorised_head_probe.elf
$(BUILD_DIR)/factorised_head_probe.elf: $(OBJS)

$(BUILD_DIR)/main.o: main.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<