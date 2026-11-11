N64_INST ?= $(HOME)/.local/share/n64-toolchain
ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon/toolchain prefix)
endif
export N64_INST

.DEFAULT_GOAL := all
BUILD_DIR ?= obj
SOURCE_DIR = .
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "Tensor64 SOL5 NormQ"
CFLAGS += -I. -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

OBJS = $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/main.o $(BUILD_DIR)/sol5_normq_rspq.o \
       $(BUILD_DIR)/sol5_normq_ref.o $(BUILD_DIR)/rsp_sol5_normq.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all native host-test clean
all: native
native: sol5_normq.z64

sol5_normq.z64: $(BUILD_DIR)/sol5_normq.elf
$(BUILD_DIR)/sol5_normq.elf: $(OBJS)

$(BUILD_DIR)/main.o: main.c sol5_normq_rsp.h sol5_normq.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sol5_normq_rspq.o: sol5_normq_rspq.c sol5_normq_rsp.h sol5_normq.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sol5_normq_ref.o: sol5_normq_ref.c sol5_normq.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

HOST_CC ?= cc
host-test:
	@mkdir -p $(BUILD_DIR)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off \
	  sol5_normq_ref.c host_test.c -lm -o $(BUILD_DIR)/host_test
	$(BUILD_DIR)/host_test

clean:
	rm -rf $(BUILD_DIR) sol5_normq.z64 sol5_normq.elf sol5_normq.map

-include $(wildcard $(BUILD_DIR)/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<