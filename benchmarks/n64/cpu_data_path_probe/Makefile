# CPU data-path probe ROM (Beads b-5fbif.9). `make` builds cpu_data_path_probe.z64;
# `make ares` runs it headless in Ares (EMU only, never physical timing).
N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
PROJECT_ROOT := ../../..
SOURCE_DIR := .
BUILD_DIR := obj
ROM := cpu_data_path_probe.z64
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
N64_ROM_TITLE = "T64 CPU DataPath"
CFLAGS += -I. -I.. -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

# Step 9 (STEP9_RUN_SHEET.md): sustained pack-scale PI stream.  STEP9=1 adds
# the anchor + sustained + load matrix + chunk sweep after the row matrix and
# appends a payload as large as the adopted 18,361,720 B pack.
STEP9 ?= 0
PAYLOAD_BYTES ?= 2097152

UCODES = rsp_dma_loop rsp_compute_loop
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o \
       $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES)))
T64_BUILD_SHA ?= $(shell git rev-parse --short=8 HEAD 2>/dev/null || echo uncommitted)
CFLAGS += -DT64_BUILD_SHA=\"$(T64_BUILD_SHA)\" -DSTEP9_SUSTAINED=$(STEP9)

.PHONY: all clean ares test
all: $(ROM)
	printf 'NZL' | dd of=$(ROM) bs=1 seek=59 conv=notrunc 2>/dev/null
	python3 append_payload.py $(ROM) $(PAYLOAD_BYTES)
$(ROM): $(BUILD_DIR)/$(basename $(ROM)).elf
$(BUILD_DIR)/$(basename $(ROM)).elf: $(OBJS)
$(BUILD_DIR)/main.o: main.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<
test:
	python3 test_analyze_log.py
ares: all
	python3 run_ares.py
clean:
	rm -rf $(BUILD_DIR) $(ROM) ares_run.log ares_analysis.json
-include $(wildcard $(BUILD_DIR)/*.d)
