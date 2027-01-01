PROJECT_ROOT ?= ../../..
SWEEP_SET ?= S
BUILD_DIR ?= build_$(SWEEP_SET)
ROM_BUILD_ID ?= pi-dom1-soak-v1
HOST_CC ?= cc

TARGET = pi_dom1_soak_probe_$(SWEEP_SET)

N64_ROM_TITLE = "T64 PI Soak"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot

CFLAGS += -I. -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math \
	-DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"' \
	-DT64_PI_SWEEP_SET=$(SWEEP_SET)

ifeq ($(SWEEP_SET),H)
CFLAGS += -DT64_SOAK_HEADROOM=1
endif

ifeq ($(SWEEP_SET),R)
CFLAGS += -DT64_SOAK_RLS=1
endif

ifeq ($(SWEEP_SET),P)
CFLAGS += -DT64_SOAK_PWD2=1
endif

ifneq ($(MAKECMDGOALS),clean)
ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
include $(N64_INST)/include/n64.mk
PWD0_REQUIRE_ARM := 1
include $(PROJECT_ROOT)/benchmarks/n64/pi_pwd0.mk
endif

# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math

OBJS = $(BUILD_DIR)/main.o \
	$(BUILD_DIR)/sc64aux.o \
	$(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all clean roms

all: $(TARGET).z64 pi_dom1_soak_probe.z64

$(TARGET).z64: $(BUILD_DIR)/$(TARGET).elf $(BUILD_DIR)/$(TARGET).dfs

pi_dom1_soak_probe.z64: $(TARGET).z64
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

roms:
	$(MAKE) SWEEP_SET=S
	$(MAKE) SWEEP_SET=H
	$(MAKE) SWEEP_SET=R

clean:
	rm -rf build_* pi_dom1_soak_probe*.z64 __pycache__

-include $(wildcard $(BUILD_DIR)/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<