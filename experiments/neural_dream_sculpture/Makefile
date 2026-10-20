ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the installed libdragon prefix)
endif
BUILD_DIR ?= build
DREAM_CI4 ?= 0
ROM_NAME ?= dream_ci8
N64_ROM_TITLE = "Tensor64 Neural Dream"
N64_ROM_ELFCOMPRESS = 0
N64_MKDFS_ROOT = filesystem
CFLAGS += -I. -DDREAM_CI4=$(DREAM_CI4)
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
.DEFAULT_GOAL := all
.PHONY: all clean
all: $(ROM_NAME).z64
$(ROM_NAME).z64: $(BUILD_DIR)/$(ROM_NAME).elf $(BUILD_DIR)/$(ROM_NAME).dfs
$(BUILD_DIR)/main.o: main.c nca_weights.h ../../benchmarks/n64/crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<
$(BUILD_DIR)/sc64aux.o: ../../benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<
$(BUILD_DIR)/crash_recovery.o: ../../benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<
$(BUILD_DIR)/$(ROM_NAME).elf: $(OBJS)
clean:
	rm -rf $(BUILD_DIR) dream_ci4.z64 dream_ci8.z64
