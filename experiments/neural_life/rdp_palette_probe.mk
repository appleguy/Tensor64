# Standalone opt-in hardware/ares RDP palette probe, not Neural Life art.
ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST)
endif
N64_ROM_TITLE = "Life RDP palette test"
N64_ROM_ELFCOMPRESS = 0
N64_MKDFS_ROOT = filesystem
ROM_NAME ?= neural_life_rdp_palette_probe
BUILD_DIR ?= build/rdp_palette_probe
RDP_W ?= 64
RDP_H ?= 32
RDP_TINT ?= 0
CFLAGS += -O2 -I../../benchmarks/n64 -DRDP_W=$(RDP_W) -DRDP_H=$(RDP_H) -DRDP_TINT=$(RDP_TINT)
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
OBJECTS = $(BUILD_DIR)/rdp_palette_probe.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/sc64aux.o
.DEFAULT_GOAL := all
.PHONY: all
all: $(ROM_NAME).z64
$(ROM_NAME).z64: $(BUILD_DIR)/$(ROM_NAME).elf $(BUILD_DIR)/$(ROM_NAME).dfs
$(BUILD_DIR)/$(ROM_NAME).elf: $(OBJECTS)
$(BUILD_DIR)/crash_recovery.o: ../../benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<
$(BUILD_DIR)/sc64aux.o: ../../benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<
