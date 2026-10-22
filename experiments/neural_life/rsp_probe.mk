# Standalone numerical guest probe; does not enable RSP in Neural Life art.
ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the installed libdragon prefix)
endif
N64_ROM_TITLE = "Tensor64 LIFE RSP tile"
N64_ROM_ELFCOMPRESS = 0
N64_MKDFS_ROOT = filesystem
ROM_NAME ?= neural_life_rsp_tile_v1
BUILD_DIR ?= build/rsp_tile_v1
CFLAGS += -O2 -I. -I../../benchmarks/n64
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
OBJECTS = $(BUILD_DIR)/rsp_probe_main.o $(BUILD_DIR)/rsp_fine.o \
          $(BUILD_DIR)/rsp_fine_c.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/sc64aux.o
.DEFAULT_GOAL := all
.PHONY: all
all: $(ROM_NAME).z64
$(ROM_NAME).z64: $(BUILD_DIR)/$(ROM_NAME).elf $(BUILD_DIR)/$(ROM_NAME).dfs
$(BUILD_DIR)/$(ROM_NAME).elf: $(OBJECTS)
# Source name rsp_fine.c would collide with RSP assembly's object;
# compile host-side transport as a separate rsp_fine_c.o.
$(BUILD_DIR)/rsp_fine_c.o: rsp_fine.c rsp_fine.h fine_world.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<
$(BUILD_DIR)/rsp_probe_main.o: rsp_probe_main.c rsp_fine.h fine_world.h
$(BUILD_DIR)/rsp_fine.o: rsp_fine.S
$(BUILD_DIR)/crash_recovery.o: ../../benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<
$(BUILD_DIR)/sc64aux.o: ../../benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<
