N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
BUILD_DIR ?= obj
PROJECT_ROOT ?= ../../..
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 G3 Cache Wrapper"
CFLAGS += -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"
.PHONY: all
all: g3_attention_cache_probe.z64
g3_attention_cache_probe.z64: $(BUILD_DIR)/g3_attention_cache_probe.elf
$(BUILD_DIR)/g3_attention_cache_probe.elf: $(OBJS)
$(BUILD_DIR)/kernel_cache_inv.h: ../heldout_x5_v6/x5v6_main.c
	@mkdir -p $(dir $@)
	@awk '/^static inline void kernel_cache_inv\(/ { copying=1 } copying {print} copying && /^}/ {exit}' $< > $@
	@grep -q '^static inline void kernel_cache_inv(' $@
$(BUILD_DIR)/main.o: main.c $(BUILD_DIR)/kernel_cache_inv.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I$(BUILD_DIR) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
-include $(wildcard $(BUILD_DIR)/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<