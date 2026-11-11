PROJECT_ROOT ?= ../../..
SWEEP_SET ?= A
BUILD_DIR ?= build_$(SWEEP_SET)
ROM_BUILD_ID ?= pi-timing-sweep-v1
HOST_CC ?= cc

TARGET = pi_timing_sweep_probe_$(SWEEP_SET)

N64_ROM_TITLE = "T64 PI Sweep $(SWEEP_SET)"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot

CFLAGS += -I. -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math \
	-DT64_BUILD_SHA='"$(shell git rev-parse --short=8 HEAD)"' \
	-DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"' \
	-DT64_PI_SWEEP_SET=$(SWEEP_SET)

ifneq ($(MAKECMDGOALS),clean)
ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
include $(N64_INST)/include/n64.mk
endif

# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math

OBJS = $(BUILD_DIR)/main.o \
	$(BUILD_DIR)/sc64aux.o \
	$(BUILD_DIR)/crash_recovery.o \
	$(BUILD_DIR)/t64_status.o

.PHONY: all clean roms

all: $(TARGET).z64 pi_timing_sweep_probe.z64

$(TARGET).z64: $(BUILD_DIR)/$(TARGET).elf $(BUILD_DIR)/$(TARGET).dfs

pi_timing_sweep_probe.z64: $(TARGET).z64
	cp $< $@

$(BUILD_DIR)/$(TARGET).elf: $(OBJS)

$(BUILD_DIR)/$(TARGET).dfs: $(BUILD_DIR)/fsroot/payload.bin

$(BUILD_DIR)/fsroot/payload.bin: gen_payload.py
	@mkdir -p $(dir $@)
	python3 gen_payload.py $@

$(BUILD_DIR)/main.o: main.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c $(PROJECT_ROOT)/benchmarks/n64/sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/t64_status.o: $(PROJECT_ROOT)/benchmarks/n64/common/t64_status.c $(PROJECT_ROOT)/benchmarks/n64/common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@

roms:
	$(MAKE) SWEEP_SET=A
	$(MAKE) SWEEP_SET=B
	$(MAKE) SWEEP_SET=C
	$(MAKE) SWEEP_SET=D
	$(MAKE) SWEEP_SET=E

clean:
	rm -rf build_* pi_timing_sweep_probe*.z64 __pycache__

-include $(wildcard $(BUILD_DIR)/*.d)
