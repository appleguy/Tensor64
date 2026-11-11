N64_INST ?= $(HOME)/.local/share/n64-toolchain
ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon/toolchain prefix)
endif
export N64_INST

.DEFAULT_GOAL := all
CRASH_TEST_MODE ?= cpu
BUILD_DIR ?= obj-$(CRASH_TEST_MODE)
PROJECT_ROOT ?= ../../..
SOURCE_DIR = .
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "Crash Test Probe $(CRASH_TEST_MODE)"
CFLAGS += -I. -I.. -O2 -fno-fast-math -ffp-contract=off
ifeq ($(CRASH_TEST_MODE),cpu)
CRASH_TEST_MODE_ID = 0
else ifeq ($(CRASH_TEST_MODE),rsp)
CRASH_TEST_MODE_ID = 1
else ifeq ($(CRASH_TEST_MODE),assert)
CRASH_TEST_MODE_ID = 2
else ifeq ($(CRASH_TEST_MODE),assertf)
CRASH_TEST_MODE_ID = 3
else
$(error unsupported CRASH_TEST_MODE=$(CRASH_TEST_MODE); expected cpu, rsp, assert, or assertf)
endif
CFLAGS += -DCRASH_TEST_MODE_ID=$(CRASH_TEST_MODE_ID)
include $(N64_INST)/include/n64.mk
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

ROM_NAME = crash_test_probe_$(CRASH_TEST_MODE)
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all build-cpu build-rsp build-assert build-assertf clean
all: build-cpu build-rsp build-assert build-assertf

build-cpu:
	$(MAKE) --no-print-directory CRASH_TEST_MODE=cpu BUILD_DIR=obj-cpu crash_test_probe_cpu.z64

build-rsp:
	$(MAKE) --no-print-directory CRASH_TEST_MODE=rsp BUILD_DIR=obj-rsp crash_test_probe_rsp.z64

build-assert:
	$(MAKE) --no-print-directory CRASH_TEST_MODE=assert BUILD_DIR=obj-assert crash_test_probe_assert.z64

build-assertf:
	$(MAKE) --no-print-directory CRASH_TEST_MODE=assertf BUILD_DIR=obj-assertf crash_test_probe_assertf.z64

$(ROM_NAME).z64: $(BUILD_DIR)/$(ROM_NAME).elf
$(BUILD_DIR)/$(ROM_NAME).elf: $(OBJS)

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
	rm -rf obj-cpu obj-rsp obj-assert obj-assertf *.z64 *.elf *.sym *.stripped


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<