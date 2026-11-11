N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
PROJECT_ROOT := ../../..
SOURCE_DIR := .
BUILD_DIR := obj
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
N64_ROM_TITLE = "T64 RSP LaneSum"
CFLAGS += -I. -I.. -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

# Harness ucodes are linked into the ROM; rsp_lsum_prod / rsp_lsum_prodsig are full-overlay builds assembled only for the IMEM size check.
UCODES = rsp_lsum_baseline rsp_lsum_merged rsp_lsum_sig rsp_lsum_empty
SIZE_UCODES = rsp_lsum_prod rsp_lsum_prodsig
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o \
       $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES)))
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

HOST_CC ?= cc
.PHONY: all clean generate host-test bytecheck test
host-test:
	@mkdir -p $(BUILD_DIR)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -I. -I.. host_test.c -o $(BUILD_DIR)/host_test
	$(BUILD_DIR)/host_test

bytecheck: $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES) $(SIZE_UCODES)))
	python3 bytecheck.py

# Only checks already captured logs and the host oracles; never launches hardware/emulator.
test: all host-test bytecheck
	python3 -m unittest -v test_sigref.py test_analyze_log.py test_run_console.py
all: rsp_lane_sum_probe.z64
	printf 'NZL' | dd of=rsp_lane_sum_probe.z64 bs=1 seek=59 conv=notrunc 2>/dev/null
generate: $(addsuffix .S,$(UCODES) $(SIZE_UCODES))
$(addsuffix .S,$(UCODES) $(SIZE_UCODES)): generate.py lanesum_transform.py $(PROJECT_ROOT)/benchmarks/n64/kernels/rsp_scaled_i4.S
	python3 generate.py
$(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES) $(SIZE_UCODES))): $(addsuffix .S,$(UCODES) $(SIZE_UCODES))
rsp_lane_sum_probe.z64: $(BUILD_DIR)/rsp_lane_sum_probe.elf
$(BUILD_DIR)/rsp_lane_sum_probe.elf: $(OBJS)
$(BUILD_DIR)/main.o: main.c fixture.h sigref.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -rf obj rsp_lane_sum_probe.z64 rsp_lane_sum_probe.*elf $(addsuffix .S,$(UCODES) $(SIZE_UCODES))
-include $(wildcard $(BUILD_DIR)/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<