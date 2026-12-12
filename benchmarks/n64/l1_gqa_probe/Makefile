N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
SOURCE_DIR := .
BUILD_DIR := obj
N64_MKDFS_ROOT := $(BUILD_DIR)/fsroot
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 GQA L1"
T64_PI_PWD ?= 3
CFLAGS += -DT64_PI_PWD=$(T64_PI_PWD) -I. -I.. -I$(BUILD_DIR) -O3 -Wall -Wno-error=unterminated-string-initialization
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

.PHONY: all
all: l1_gqa_probe.z64
l1_gqa_probe.z64: $(BUILD_DIR)/l1_gqa_probe.elf $(BUILD_DIR)/l1_gqa_probe.dfs
$(BUILD_DIR)/l1_gqa_probe.elf: $(addprefix $(BUILD_DIR)/,main.o rsp_l1gqa.o sc64aux.o crash_recovery.o t64_status.o)
$(BUILD_DIR)/l1_gqa_probe.dfs: $(BUILD_DIR)/fsroot/gqa.bin
$(BUILD_DIR)/fsroot/gqa.bin: gqa.bin
	mkdir -p $(@D)
	cp $< $@
$(BUILD_DIR)/rsp_l1gqa.o: $(BUILD_DIR)/dot8.inc
$(BUILD_DIR)/dot8.inc: schedule.py
	mkdir -p $(@D)
	python3 schedule.py
$(BUILD_DIR)/main.o: main.c l1_bridge.h ../common/t64_pi_profile.h fixture.h ../heldout_x5_v6/x5v6_expf.h
	mkdir -p $(@D)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	mkdir -p $(@D)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	mkdir -p $(@D)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	mkdir -p $(@D)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
