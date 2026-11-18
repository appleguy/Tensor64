N64_INST ?= $(firstword $(wildcard $(HOME)/.local/share/n64-toolchain /Users/tech/.local/share/n64-toolchain))
export N64_INST

.DEFAULT_GOAL := all
BUILD_DIR := build
PYTHON ?= python3
export PYTHONDONTWRITEBYTECODE=1
LIBDRAGON_PREVIEW := 0
N64_ROM_ELFCOMPRESS := 0
PROBE_BUILD_ID ?= rsp-opcode-v1
CFLAGS += -I. -I$(BUILD_DIR) -DPROBE_BUILD_ID='"$(PROBE_BUILD_ID)"'
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE = "T64 RSP Opcode Probe"
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
LDFLAGS += --wrap=debug_assert_func_f
OBJS := $(BUILD_DIR)/main.o $(BUILD_DIR)/recovery.o $(BUILD_DIR)/t64_status.o $(BUILD_DIR)/microcode.o

.PHONY: all generate host-test clean FORCE
all: t64_rsp_opcode_probe.z64

generate: $(BUILD_DIR)/generated.stamp
$(BUILD_DIR)/generated.stamp: gen_cases.py isa.py oracle.py
	@mkdir -p $(BUILD_DIR)
	$(PYTHON) gen_cases.py --outdir $(BUILD_DIR)
	touch $@
$(BUILD_DIR)/cases_gen.h $(BUILD_DIR)/microcode.S $(BUILD_DIR)/case_list.json: $(BUILD_DIR)/generated.stamp

$(BUILD_DIR)/main.o: main.c $(BUILD_DIR)/cases_gen.h FORCE
	$(CC) $(CFLAGS) -c -o $@ $<
$(BUILD_DIR)/recovery.o: recovery.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c -o $@ $<
$(BUILD_DIR)/microcode.o: $(BUILD_DIR)/microcode.S
	$(CC) $(ASFLAGS) -c -o $@ $<
$(BUILD_DIR)/t64_rsp_opcode_probe.elf: $(OBJS)
t64_rsp_opcode_probe.z64: $(BUILD_DIR)/t64_rsp_opcode_probe.elf

host-test:
	$(PYTHON) -m unittest -v test_oracle.py test_verify_capture.py test_build_receipt.py

clean:
	rm -rf $(BUILD_DIR) t64_rsp_opcode_probe.z64


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d)
