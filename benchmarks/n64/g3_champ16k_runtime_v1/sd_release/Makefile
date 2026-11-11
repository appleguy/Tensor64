ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
PROJECT_ROOT ?= ../../../..
BUILD_DIR ?= build
N64_ROM_TITLE = "T64 SD release"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
CFLAGS += -DT64_BUILD_SHA=\"$(shell git -C $(PROJECT_ROOT) rev-parse --short=8 HEAD 2>/dev/null || printf unknown)\" -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o
.PHONY: all
all: sd_release.z64
sd_release.z64: $(BUILD_DIR)/sd_release.elf
$(BUILD_DIR)/sd_release.elf: $(OBJS)
$(BUILD_DIR)/main.o: main.c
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
