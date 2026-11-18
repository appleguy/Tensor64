ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the existing native libdragon toolchain prefix)
endif

.DEFAULT_GOAL := all
BUILD_DIR := build
PYTHON := /Volumes/NVM/AI_Agent_Runtime/venvs/t64-predictor-fitter-20261026/bin/python
export PYTHONDONTWRITEBYTECODE=1
LIBDRAGON_PREVIEW := 0
N64_ROM_ELFCOMPRESS := 0
PAIR_BUILD_ID ?= unbuilt
CFLAGS += -I. -I$(BUILD_DIR) -DPAIR_BUILD_ID='"$(PAIR_BUILD_ID)"'
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE = "T64 RSP Pair Hazard"
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
LDFLAGS += --wrap=debug_assert_func_f
OBJS := $(BUILD_DIR)/main.o $(BUILD_DIR)/recovery.o $(BUILD_DIR)/t64_status.o $(BUILD_DIR)/microcode.o

.PHONY: all generate host-test FORCE
all: t64_rsp_pairing_ident_probe.z64

generate: $(BUILD_DIR)/generated.stamp
$(BUILD_DIR)/generated.stamp: gen_cases.py isa.py oracle.py
	@mkdir -p $(BUILD_DIR)
	$(PYTHON) gen_cases.py --outdir $(BUILD_DIR)
	touch $@
$(BUILD_DIR)/cases_gen.h $(BUILD_DIR)/microcode.S: $(BUILD_DIR)/generated.stamp

# Recompile the small CPU entrypoint so changing PAIR_BUILD_ID cannot reuse
# an object carrying a previous identity. RSP images remain frozen.
$(BUILD_DIR)/main.o: main.c $(BUILD_DIR)/cases_gen.h FORCE
	$(CC) $(CFLAGS) -c -o $@ $<
$(BUILD_DIR)/recovery.o: recovery.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c -o $@ $<
# RSP words are already final. Assemble as read-only CPU data, with no
# assembler scheduling, pseudoinstructions or link-time RSP relocations.
$(BUILD_DIR)/microcode.o: $(BUILD_DIR)/microcode.S
	$(CC) $(ASFLAGS) -c -o $@ $<
$(BUILD_DIR)/t64_rsp_pairing_ident_probe.elf: $(OBJS)
t64_rsp_pairing_ident_probe.z64: $(BUILD_DIR)/t64_rsp_pairing_ident_probe.elf

host-test:
	$(PYTHON) -m unittest -v test_oracle.py test_verify_capture.py test_build_receipt.py


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d)
