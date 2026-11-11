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

UCODES = rsp_stopwatch_baseline rsp_stopwatch_early rsp_stopwatch_hoist rsp_stopwatch_empty
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o \
       $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES)))
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

HOST_CC ?= cc
.PHONY: all clean generate host-test bytecheck test
host-test:
	@mkdir -p $(BUILD_DIR)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
	  -I../kernels host_test.c ../kernels/gemv_i4.c -lm -o $(BUILD_DIR)/host_test
	$(BUILD_DIR)/host_test

bytecheck: $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES)))
	python3 bytecheck.py

# Only checks an already captured emulator log; never launches hardware/emulator.
test: all host-test bytecheck
	python3 -m unittest -v test_analyze_log.py test_run_console.py
all: rsp_scaled_group_probe.z64
	printf 'NZL' | dd of=rsp_scaled_group_probe.z64 bs=1 seek=59 conv=notrunc 2>/dev/null
generate: $(addsuffix .S,$(UCODES))
$(addsuffix .S,$(UCODES)): generate.py $(PROJECT_ROOT)/benchmarks/n64/kernels/rsp_scaled_i4.S $(PROJECT_ROOT)/codesign/event_sim/rsp_pipe_rank.py
	python3 generate.py
$(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UCODES))): $(addsuffix .S,$(UCODES))
rsp_scaled_group_probe.z64: $(BUILD_DIR)/rsp_scaled_group_probe.elf
$(BUILD_DIR)/rsp_scaled_group_probe.elf: $(OBJS)
$(BUILD_DIR)/main.o: main.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -rf obj rsp_scaled_group_probe.z64 rsp_stopwatch_probe.*elf $(addsuffix .S,$(UCODES))
-include $(wildcard $(BUILD_DIR)/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<