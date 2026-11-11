N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
PROJECT_ROOT ?= ../../..
BUILD_DIR ?= build
ROM_BUILD_ID ?= weight-check-probe-v1
TARGET = weight_check_probe

N64_ROM_TITLE = "T64 Weight Check"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot

CFLAGS += -I. -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math \
	-DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"'

ifneq ($(MAKECMDGOALS),clean)
include $(N64_INST)/include/n64.mk
endif

# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math

OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

HOST_CC ?= cc
.PHONY: all clean test

all: $(TARGET).z64

# Host oracle (C checks vs Python references) and the log analyzer tests; never launches the emulator or the console.
test:
	python3 -m pytest test_weight_check_probe.py test_analyze_log.py -q -p no:cacheprovider

$(TARGET).z64: $(BUILD_DIR)/$(TARGET).elf $(BUILD_DIR)/$(TARGET).dfs

$(BUILD_DIR)/$(TARGET).elf: $(OBJS)

$(BUILD_DIR)/$(TARGET).dfs: $(BUILD_DIR)/fsroot/payload.bin $(BUILD_DIR)/fsroot/checks.bin

$(BUILD_DIR)/fsroot/payload.bin $(BUILD_DIR)/fsroot/checks.bin: gen_payload.py
	@mkdir -p $(dir $@)
	python3 gen_payload.py $(BUILD_DIR)/fsroot

$(BUILD_DIR)/main.o: main.c wc_checks.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c $(PROJECT_ROOT)/benchmarks/n64/sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf build $(TARGET).z64 __pycache__

-include $(wildcard $(BUILD_DIR)/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<