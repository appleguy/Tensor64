N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
SOURCE_DIR := .
BUILD_DIR := obj
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
N64_ROM_TITLE = "T64 CPU Numerics"
CFLAGS += -I. -I.. -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
all: cpu_whole_numerics_probe.z64
	printf 'NZL' | dd of=$< bs=1 seek=59 conv=notrunc 2>/dev/null
cpu_whole_numerics_probe.z64: $(BUILD_DIR)/cpu_whole_numerics_probe.elf
$(BUILD_DIR)/cpu_whole_numerics_probe.elf: $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o $(BUILD_DIR)/norm_quant.o $(BUILD_DIR)/swiglu.o
$(BUILD_DIR)/main.o: main.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/norm_quant.o: ../kernels/norm_quant.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/swiglu.o: ../kernels/swiglu.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d)
