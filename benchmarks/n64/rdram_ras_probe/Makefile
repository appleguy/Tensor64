ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

PROBE_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD_DIR ?= build
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
N64_ROM_TITLE = "T64 RDRAM RAS Tune"
N64_ROM_ELFCOMPRESS = 0
T64_RAS_BUILD_ID ?= unbuilt
T64_RAS_PAK ?= 0
T64_RAS_READ_ONLY ?= 1
T64_RAS_SINGLE_CANDIDATE ?= 0
T64_RAS_FIELD ?= 1
T64_RAS_VALUE ?= 2
T64_LADDER_KIND ?= 0
T64_RI_REFRESH_FIELD ?= 0
T64_RI_REFRESH_VALUE ?= 51
PI_ASSET_BYTES = 196608

ifeq ($(T64_LADDER_KIND),0)
MAIN_SOURCE = main.c
else
MAIN_SOURCE = timing_ladder.c
endif

CFLAGS += -I. -DT64_RAS_BUILD_ID='"$(T64_RAS_BUILD_ID)"' -DT64_RAS_PAK=$(T64_RAS_PAK) \
	-DT64_RAS_READ_ONLY=$(T64_RAS_READ_ONLY) -DT64_RAS_SINGLE_CANDIDATE=$(T64_RAS_SINGLE_CANDIDATE) \
	-DT64_RAS_FIELD=$(T64_RAS_FIELD) -DT64_RAS_VALUE=$(T64_RAS_VALUE) \
	-DT64_LADDER_KIND=$(T64_LADDER_KIND) -DT64_RI_REFRESH_FIELD=$(T64_RI_REFRESH_FIELD) \
	-DT64_RI_REFRESH_VALUE=$(T64_RI_REFRESH_VALUE)

# The ladder includes the established v6 helper translation unit and intentionally uses only a subset.
ifneq ($(T64_LADDER_KIND),0)
CFLAGS += -Wno-unused-function
endif

include $(N64_INST)/include/n64.mk
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f -e,t64_stack_entry

OBJS = $(BUILD_DIR)/t64_stack_entry.o $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all clean
all: t64_rdram_ras.z64

t64_rdram_ras.z64: $(BUILD_DIR)/t64_rdram_ras.elf $(BUILD_DIR)/t64_rdram_ras.dfs

$(BUILD_DIR)/t64_rdram_ras.dfs: $(BUILD_DIR)/fsroot/ras_pi.bin

$(BUILD_DIR)/fsroot/ras_pi.bin: $(PROBE_DIR)/../gen_pi_payload.py
	@mkdir -p $(dir $@)
	python3 $< $@ --size $(PI_ASSET_BYTES)

$(BUILD_DIR)/main.o: $(PROBE_DIR)/$(MAIN_SOURCE) $(PROBE_DIR)/main.c $(PROBE_DIR)/timing_ladder.c \
	$(PROBE_DIR)/record_format.h $(PROBE_DIR)/../crash_recovery.h $(PROBE_DIR)/../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $(PROBE_DIR)/$(MAIN_SOURCE)

$(BUILD_DIR)/t64_stack_entry.o: $(PROBE_DIR)/t64_stack_entry.S
	@mkdir -p $(dir $@)
	$(CC) -c $(ASFLAGS) -o $@ $<

$(BUILD_DIR)/sc64aux.o: $(PROBE_DIR)/../sc64aux.c $(PROBE_DIR)/../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/crash_recovery.o: $(PROBE_DIR)/../crash_recovery.c $(PROBE_DIR)/../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/t64_rdram_ras.elf: $(OBJS)

clean:
	rm -rf build t64_rdram_ras.z64


$(BUILD_DIR)/t64_status.o: $(PROBE_DIR)/../common/t64_status.c $(PROBE_DIR)/../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $(PROBE_DIR)/../common/t64_status.c