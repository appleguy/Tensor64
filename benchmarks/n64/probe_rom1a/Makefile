ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

.DEFAULT_GOAL := all
PROJECT_ROOT ?= ../../..
SOURCE_DIR = $(PROJECT_ROOT)/benchmarks/n64/probe_rom1a
BUILD_DIR ?= obj
ROM_BUILD_ID ?= missing
N64_ROM_ELFCOMPRESS = 0

CFLAGS += -I$(SOURCE_DIR) -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math \
          -DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"' -DT64_SC64_DEV_RELAUNCH=0

include $(N64_INST)/include/n64.mk

N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math
N64_ROM_TITLE = "T64 Probe ROM 1a"

OBJS = $(BUILD_DIR)/main.o \
       $(BUILD_DIR)/hardware_telemetry.o \
       $(BUILD_DIR)/sc64aux.o \
       $(BUILD_DIR)/crash_recovery.o \
       $(BUILD_DIR)/rsp_scaled_i4.o \
       $(BUILD_DIR)/rsp_i4_probe.o

.PHONY: all clean
all: probe_rom1a.z64

probe_rom1a.z64: $(BUILD_DIR)/probe_rom1a.elf
$(BUILD_DIR)/probe_rom1a.elf: $(OBJS)

$(BUILD_DIR)/main.o: $(SOURCE_DIR)/main.c $(SOURCE_DIR)/oracle_contract.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/hardware_telemetry.o: $(PROJECT_ROOT)/benchmarks/n64/hardware_telemetry.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/rsp_scaled_i4.o: $(PROJECT_ROOT)/benchmarks/n64/kernels/rsp_scaled_i4.S
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/rsp_i4_probe.o: $(SOURCE_DIR)/rsp_i4_probe.S
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f probe_rom1a.z64 $(BUILD_DIR)/probe_rom1a.elf

-include $(wildcard $(BUILD_DIR)/*.d)
