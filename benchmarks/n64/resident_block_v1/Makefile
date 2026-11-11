ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
.DEFAULT_GOAL := all
BUILD_DIR ?= obj
PROJECT_ROOT ?= ../../..
SOURCE_DIR = $(PROJECT_ROOT)/benchmarks/n64/resident_block_v1
ROM_BUILD_ID ?= missing
N64_ROM_ELFCOMPRESS = 0
CFLAGS += -I$(SOURCE_DIR) -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off -DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"' -DT64_SC64_DEV_RELAUNCH=0 -DT64_FALCON_STATUS_INDICATOR=0
RSPASFLAGS += -DT64_FALCON_RSP_EPILOGUE=0
include $(N64_INST)/include/n64.mk
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f
# libdragon appends -ffast-math to ROM dependencies; override that inherited
# default so finite checks and the ordered scalar/RSP FP32 epilogue survive.
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
N64_ROM_TITLE = "T64 Resident Block"
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/rb_math.o $(BUILD_DIR)/hardware_telemetry.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/rsp_gemv_i4v.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"
.PHONY: all
all: resident_block_v1.z64 $(BUILD_DIR)/rsp_dense_int3_proto.o
$(BUILD_DIR)/rsp_dense_int3_proto.o: RSPASFLAGS += $(N64_RSPASFLAGS)
resident_block_v1.z64: $(BUILD_DIR)/resident_block_v1.elf
$(BUILD_DIR)/resident_block_v1.elf: $(OBJS)
$(BUILD_DIR)/hardware_telemetry.o: $(PROJECT_ROOT)/benchmarks/n64/hardware_telemetry.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
-include $(wildcard $(BUILD_DIR)/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<