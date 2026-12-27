N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
SOURCE_DIR := .
BUILD_DIR := obj
N64_ROM_TITLE = "T64 Q8 Head Select"
N64_ROM_SAVETYPE =
include $(N64_INST)/include/n64.mk

T64_BUILD_SHA ?= $(shell git rev-parse --short=8 HEAD)
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -O2 -fno-fast-math -ffp-contract=off
CFLAGS += -DT64_BUILD_SHA=\"$(T64_BUILD_SHA)\"
HOST_CC ?= cc
HOST_CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off

.PHONY: all test
all: q8_head_select.z64
q8_head_select.z64: $(BUILD_DIR)/q8_head_select.elf

# The SC64 upload guard scans raw ROM bytes for the linked status marker.
q8_head_select_operator.z64: N64_ROM_ELFCOMPRESS = 0
q8_head_select_operator.z64: $(BUILD_DIR)/q8_head_select_operator.elf

SELECT_ELFS = $(BUILD_DIR)/q8_head_select.elf $(BUILD_DIR)/q8_head_select_operator.elf
$(SELECT_ELFS): $(BUILD_DIR)/q8_head_select.o $(BUILD_DIR)/crash_recovery.o \
               $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/t64_status_romfs.o
$(SELECT_ELFS): LDFLAGS += --wrap=debug_assert_func_f

$(BUILD_DIR)/q8_head_select.o: $(SOURCE_DIR)/q8_head_select.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: $(SOURCE_DIR)/../crash_recovery.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: $(SOURCE_DIR)/../sc64aux.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/t64_status_romfs.o: $(SOURCE_DIR)/../common/t64_status.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DT64_STATUS_FONTS_ROMFS -c $< -o $@

test: $(BUILD_DIR)/q8_head_select_host
	$<

$(BUILD_DIR)/q8_head_select_host: $(SOURCE_DIR)/q8_head_select.c
	@mkdir -p $(@D)
	$(HOST_CC) $(HOST_CFLAGS) $< -lm -o $@

-include $(wildcard $(BUILD_DIR)/*.d)
