ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
PROJECT_ROOT ?= ../../..
BUILD_DIR ?= build
N64_ROM_TITLE = "T64 Falcon W8 extents"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
VERIFY_SOURCE_REV ?= $(shell git -C $(PROJECT_ROOT) rev-parse --short=8 HEAD 2>/dev/null || printf unknown)
CFLAGS += -DT64_BUILD_SHA=\"$(VERIFY_SOURCE_REV)\" \
	-I$(PROJECT_ROOT)/benchmarks/n64 -I$(PROJECT_ROOT)/experiments/neural_composer/n64 \
	-O2 -fno-fast-math \
	-DT64_EXTENTS=1
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o \
	$(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o
all: falcon_w8_extents.z64
.PHONY: all FORCE
FORCE:
falcon_w8_extents.z64: $(BUILD_DIR)/falcon_w8_extents.elf FORCE
$(BUILD_DIR)/falcon_w8_extents.elf: $(OBJS) FORCE
$(BUILD_DIR)/main.o: main.c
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
# Small verifier: compile and repack all stages for every invocation.
# A stale success would point the physical runner at the wrong extent.
$(OBJS): FORCE
-include $(wildcard $(BUILD_DIR)/*.d)
