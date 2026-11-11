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
N64_ROM_TITLE = "SOL5 RoPE Link Probe"
CFLAGS += -I. -O2 -fno-fast-math -ffp-contract=off
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"
include $(N64_INST)/include/n64.mk
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sol5_rope_rspq.o \
       $(BUILD_DIR)/sol5_rope_ref.o $(BUILD_DIR)/sc64aux.o \
       $(BUILD_DIR)/crash_recovery.o \
       $(BUILD_DIR)/rsp_sol5_rope.o $(BUILD_DIR)/t64_status.o

$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<

.PHONY: all native host-test clean
all: native
native: sol5_rope_link_probe.z64

sol5_rope_link_probe.z64: $(BUILD_DIR)/sol5_rope_link_probe.elf
$(BUILD_DIR)/sol5_rope_link_probe.elf: $(OBJS)

$(BUILD_DIR)/main.o: main.c sol5_rope_rsp.h sol5_rope.h ../sc64aux.h ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sol5_rope_rspq.o: sol5_rope_rspq.c sol5_rope_rsp.h sol5_rope.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sol5_rope_ref.o: sol5_rope_ref.c sol5_rope.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

HOST_CC ?= cc
host-test:
	@mkdir -p $(BUILD_DIR)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off \
	  sol5_rope_ref.c host_test.c -lm -o $(BUILD_DIR)/host_test
	$(BUILD_DIR)/host_test

clean:
	rm -rf $(BUILD_DIR) sol5_rope_link_probe.z64 sol5_rope_link_probe.elf \
	  sol5_rope_link_probe.map

-include $(wildcard $(BUILD_DIR)/*.d)
