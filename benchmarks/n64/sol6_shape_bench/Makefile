ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
BUILD_DIR ?= obj
PROJECT_ROOT ?= ../../..
SOURCE_DIR = $(PROJECT_ROOT)/benchmarks/n64/sol6_shape_bench
N64_ROM_ELFCOMPRESS = 0
CFLAGS += -DT64_ROM_BUILD_ID=\"$(ROM_BUILD_ID)\" -I$(PROJECT_ROOT)/benchmarks/n64/kernels -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_ROM_TITLE = "T64 SOL6 Shape Bench"
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/gemv_i4.o $(BUILD_DIR)/hardware_telemetry.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o $(BUILD_DIR)/rsp_gemv.o
all: sol6_shape_bench.z64
sol6_shape_bench.z64: $(BUILD_DIR)/sol6_shape_bench.elf
$(BUILD_DIR)/main.o: $(SOURCE_DIR)/main.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/gemv_i4.o: $(PROJECT_ROOT)/benchmarks/n64/kernels/gemv_i4.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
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
# rsp_gemv.o comes from n64.mk's %.S rule (rsp* prefix -> RSP ucode); an explicit
# $(CC) rule here would assemble the overlay as VR4300 code.
$(BUILD_DIR)/sol6_shape_bench.elf: $(OBJS)
