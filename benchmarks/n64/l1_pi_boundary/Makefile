N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
SOURCE_DIR := .
BUILD_DIR := obj

N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 PAGE CHECK"
T64_PI_PWD ?= 3
CFLAGS += -DT64_STATUS_SMALL -DT64_PI_PWD=$(T64_PI_PWD) -I. -I.. -I$(BUILD_DIR) -O3 -Wall -Wno-error=unterminated-string-initialization
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

.PHONY: all
# n64.mk adds target-specific flags at each .z64 link. Keep one ROM
# target and append the address-pinned stimulus after the SDK image.
all: program.z64 layout.py gen_fixture.py
	python3 -B layout.py $< boundary.z64
program.z64: $(BUILD_DIR)/program.elf
$(BUILD_DIR)/program.elf: $(addprefix $(BUILD_DIR)/,main.o sc64aux.o crash_recovery.o t64_status.o)
$(BUILD_DIR)/main.o: main.c probe_core.h ../common/t64_pi_profile.h ../common/t64_status.h ../sc64aux.h ../crash_recovery.h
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
