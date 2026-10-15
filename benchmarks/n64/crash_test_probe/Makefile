N64_INST ?= $(HOME)/.local/share/n64-toolchain
ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon/toolchain prefix)
endif
export N64_INST

.DEFAULT_GOAL := all
BUILD_DIR ?= obj
PROJECT_ROOT ?= ../../..
SOURCE_DIR = .
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "Crash Test Probe"
CFLAGS += -I. -I.. -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o

.PHONY: all clean
all: crash_test_probe.z64

crash_test_probe.z64: $(BUILD_DIR)/crash_test_probe.elf
$(BUILD_DIR)/crash_test_probe.elf: $(OBJS)

$(BUILD_DIR)/main.o: main.c ../sc64aux.h ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD_DIR) *.z64
