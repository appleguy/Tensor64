ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

PROJECT_ROOT ?= ../../..
BUILD_DIR ?= build
ROM_BUILD_ID ?= sd-tail-v2
HOST_CC ?= cc

N64_ROM_TITLE = "T64 SD Tail Probe"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
CFLAGS += -I. -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math \
	-DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"'

include $(N64_INST)/include/n64.mk
PWD0_REQUIRE_ARM := 1
include $(PROJECT_ROOT)/benchmarks/n64/pi_pwd0.mk
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math

OBJS = $(BUILD_DIR)/main.o \
	$(BUILD_DIR)/sc64aux.o \
	$(BUILD_DIR)/crash_recovery.o \
	$(BUILD_DIR)/sc64_sd_engram.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all clean host-test
all: sd_tail_probe.z64

sd_tail_probe.z64: $(BUILD_DIR)/sd_tail_probe.elf

$(BUILD_DIR)/sd_tail_probe.elf: $(OBJS)

$(BUILD_DIR)/main.o: main.c sd_tail_stats.h ../sd_probe_geometry.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c $(PROJECT_ROOT)/benchmarks/n64/sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64_sd_engram.o: $(PROJECT_ROOT)/benchmarks/n64/sc64_sd_engram.c $(PROJECT_ROOT)/benchmarks/n64/sc64_sd_engram.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

host-test:
	@mkdir -p $(BUILD_DIR)/host
	$(HOST_CC) -std=c11 -Wall -Wextra -Werror -I. test_stats.c -o $(BUILD_DIR)/host/test_stats
	$(BUILD_DIR)/host/test_stats
	python3 $(PROJECT_ROOT)/scripts/test_sd_tail_probe_capture.py

clean:
	rm -rf $(BUILD_DIR) sd_tail_probe.z64

-include $(wildcard $(BUILD_DIR)/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<