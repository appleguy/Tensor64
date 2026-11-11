N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
PROJECT_ROOT := ../../..
SOURCE_DIR := .
BUILD_DIR := obj
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
N64_ROM_TITLE = "T64 RSP Stopwatch"
CFLAGS += -I. -I.. -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

UCODES = rsp_stopwatch_baseline rsp_stopwatch_empty
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/norm_quant.o $(BUILD_DIR)/swiglu.o \
       $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES)))

.PHONY: all
all: g3_sp_dma_occupancy_probe.z64
	printf 'NZL' | dd of=g3_sp_dma_occupancy_probe.z64 bs=1 seek=59 conv=notrunc 2>/dev/null
	python3 append_pi_payload.py g3_sp_dma_occupancy_probe.z64
g3_sp_dma_occupancy_probe.z64: $(BUILD_DIR)/g3_sp_dma_occupancy_probe.elf
$(BUILD_DIR)/g3_sp_dma_occupancy_probe.elf: $(OBJS)
$(BUILD_DIR)/main.o: main.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/norm_quant.o: ../kernels/norm_quant.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/swiglu.o: ../kernels/swiglu.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -rf obj g3_sp_dma_occupancy_probe.z64 rsp_stopwatch_probe.*elf
-include $(wildcard $(BUILD_DIR)/*.d)
