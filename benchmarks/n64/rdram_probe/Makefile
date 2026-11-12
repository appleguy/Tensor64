ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

BUILD_DIR ?= build
SOURCE_DIR = .
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
N64_ROM_TITLE = "T64 RDRAM Probe"
N64_ROM_ELFCOMPRESS = 0

# Safe default: read-only RI/RDRAM register capture plus destructive testing
# confined to a malloc_uncached() scratch buffer.
PROBE_ENABLE_RI_LATENCY_SWEEP ?= 0
PROBE_ENABLE_RI_ERROR_DIAGNOSTIC ?= 0
PROBE_RI_LATENCY_DIRECTION ?= 1
PROBE_RI_LATENCY_MAX_STEPS ?= 3
PROBE_BUFFER_BYTES ?= 524288
PROBE_STRESS_PASSES ?= 8
PROBE_REQUIRE_HOST_ARM ?= 1
PROBE_ARM_GRACE_MS ?= 3000
PROBE_PI_BLOB_BYTES ?= 1048576

CFLAGS += -I.. -I$(N64_INST)/include -DT64_BUILD_SHA='"$(shell git rev-parse --short=8 HEAD)"' \
	-DT64_RDRAM_TUNING_ALLOW_WRITES=$(PROBE_ENABLE_RI_LATENCY_SWEEP) \
	-DT64_RDRAM_TUNING_ALLOW_ERROR_CLEAR=$(if $(filter 1,$(PROBE_ENABLE_RI_LATENCY_SWEEP) $(PROBE_ENABLE_RI_ERROR_DIAGNOSTIC)),1,0) \
	-DT64_PROBE_ENABLE_RI_LATENCY_SWEEP=$(PROBE_ENABLE_RI_LATENCY_SWEEP) \
	-DT64_PROBE_ENABLE_RI_ERROR_DIAGNOSTIC=$(PROBE_ENABLE_RI_ERROR_DIAGNOSTIC) \
	-DT64_PROBE_RI_LATENCY_DIRECTION=$(PROBE_RI_LATENCY_DIRECTION) \
	-DT64_PROBE_RI_LATENCY_MAX_STEPS=$(PROBE_RI_LATENCY_MAX_STEPS) \
	-DT64_PROBE_BUFFER_BYTES=$(PROBE_BUFFER_BYTES) \
	-DT64_PROBE_STRESS_PASSES=$(PROBE_STRESS_PASSES) \
	-DT64_PROBE_REQUIRE_HOST_ARM=$(PROBE_REQUIRE_HOST_ARM) \
	-DT64_PROBE_ARM_GRACE_MS=$(PROBE_ARM_GRACE_MS)

include $(N64_INST)/include/n64.mk
CC = $(N64_CC)
CFLAGS += $(N64_CFLAGS)
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f

OBJS = 	$(BUILD_DIR)/main.o 	$(BUILD_DIR)/probe_journal.o 	$(BUILD_DIR)/rdram_tuning.o 	$(BUILD_DIR)/sc64aux.o 	$(BUILD_DIR)/crash_recovery.o \
	$(BUILD_DIR)/t64_status.o

$(BUILD_DIR)/crash_recovery.o \
	$(BUILD_DIR)/t64_status.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	@echo "    [CC] $<"
	$(CC) -c $(CFLAGS) -o $@ $<

.PHONY: all clean readonly error_diagnostic latency_sweep

all: readonly

readonly:
	rm -rf build_readonly
	rm -f t64_rdram_probe.z64
	$(MAKE) BUILD_DIR=build_readonly PROBE_ENABLE_RI_LATENCY_SWEEP=0 t64_rdram_probe.z64
	cp t64_rdram_probe.z64 t64_rdram_readonly.z64
	python3 ../patch_telemetry_rom_header.py t64_rdram_readonly.z64
	rm -f t64_rdram_probe.z64

error_diagnostic:
	rm -rf build_error_diag
	rm -f t64_rdram_probe.z64
	$(MAKE) BUILD_DIR=build_error_diag PROBE_ENABLE_RI_LATENCY_SWEEP=0 PROBE_ENABLE_RI_ERROR_DIAGNOSTIC=1 t64_rdram_probe.z64
	cp t64_rdram_probe.z64 t64_rdram_error_diagnostic.z64
	python3 ../patch_telemetry_rom_header.py t64_rdram_error_diagnostic.z64
	rm -f t64_rdram_probe.z64

latency_sweep:
	rm -rf build_latency
	rm -f t64_rdram_probe.z64
	$(MAKE) BUILD_DIR=build_latency PROBE_ENABLE_RI_LATENCY_SWEEP=1 t64_rdram_probe.z64
	cp t64_rdram_probe.z64 t64_rdram_latency_sweep.z64
	python3 ../patch_telemetry_rom_header.py t64_rdram_latency_sweep.z64
	rm -f t64_rdram_probe.z64

t64_rdram_probe.z64: $(BUILD_DIR)/t64_rdram_probe.elf $(BUILD_DIR)/t64_rdram_probe.dfs

$(BUILD_DIR)/t64_rdram_probe.dfs: $(BUILD_DIR)/fsroot/pi_blob.bin

$(BUILD_DIR)/fsroot/pi_blob.bin: ../gen_pi_payload.py
	@mkdir -p $(dir $@)
	python3 $< $@ --size $(PROBE_PI_BLOB_BYTES)

$(BUILD_DIR)/t64_rdram_probe.elf: $(OBJS)

$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	@echo "    [CC] $<"
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/rdram_tuning.o: ../rdram_tuning.c ../rdram_tuning.h
	@mkdir -p $(dir $@)
	@echo "    [CC] $<"
	$(CC) -c $(CFLAGS) -o $@ $<

clean:
	rm -rf build build_readonly build_error_diag build_latency 		t64_rdram_probe.z64 t64_rdram_readonly.z64 		t64_rdram_error_diagnostic.z64 t64_rdram_latency_sweep.z64

$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(dir $@)
	@echo "    [CC] $<"
	$(CC) -c $(CFLAGS) -o $@ $<
