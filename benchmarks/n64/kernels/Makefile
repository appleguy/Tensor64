ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

.DEFAULT_GOAL := all
BUILD_DIR ?= obj
PROJECT_ROOT ?= ../../..
SOURCE_DIR = $(PROJECT_ROOT)/benchmarks/n64/kernels
ROM_BUILD_ID ?= missing
N64_ROM_ELFCOMPRESS = 0

CFLAGS += -I$(SOURCE_DIR) -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off \
          -DT64_ROM_BUILD_ID='"$(ROM_BUILD_ID)"' -DT64_SC64_DEV_RELAUNCH=0 -DT64_FALCON_STATUS_INDICATOR=0

include $(N64_INST)/include/n64.mk
# Route libdragon assertf() into crash_recovery.c's bounded AUX reboot path.
LDFLAGS += --wrap=debug_assert_func_f

N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
N64_ROM_TITLE = "T64 Kernel Benchmark"

OBJS = $(BUILD_DIR)/kernel_bench_main.o \
       $(BUILD_DIR)/gemv_i4.o \
       $(BUILD_DIR)/norm_quant.o \
       $(BUILD_DIR)/swiglu.o \
       $(BUILD_DIR)/rope.o \
       $(BUILD_DIR)/attn_gqa.o \
       $(BUILD_DIR)/head_argmax.o \
       $(BUILD_DIR)/kv_store.o \
       $(BUILD_DIR)/utils.o \
       $(BUILD_DIR)/hardware_telemetry.o \
       $(BUILD_DIR)/sc64aux.o \
       $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o \
       $(BUILD_DIR)/rsp_scaled_i4.o \
       $(BUILD_DIR)/rsp_attention_kv.o

.PHONY: all
all: kernel_bench.z64

kernel_bench.z64: $(BUILD_DIR)/kernel_bench.elf
$(BUILD_DIR)/kernel_bench.elf: $(OBJS)

$(BUILD_DIR)/hardware_telemetry.o: $(PROJECT_ROOT)/benchmarks/n64/hardware_telemetry.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@


$(BUILD_DIR)/t64_status.o: $(PROJECT_ROOT)/benchmarks/n64/common/t64_status.c $(PROJECT_ROOT)/benchmarks/n64/common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d)
