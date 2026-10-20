N64_INST ?= /Users/tech/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := guest
N64_ROM_TITLE = "Tensor64 RSP I8 Guest"
N64_ROM_ELFCOMPRESS = 0
NC_KERNEL_STAGE ?= 0
BUILD_DIR := build/guest_numeric_k$(NC_KERNEL_STAGE)
RSPASFLAGS += -DNC_KERNEL_STAGE=$(NC_KERNEL_STAGE)
ROOT := ../../..
CFLAGS += -O2 -I. -I$(ROOT)/benchmarks/n64 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
GUEST_OBJ := $(BUILD_DIR)/guest_numeric_main.o $(BUILD_DIR)/rsp_i8.o \
  $(BUILD_DIR)/rsp_i8_ref.o $(BUILD_DIR)/rsp_gemv_i8.o \
  $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/sc64aux.o
.PHONY: guest
guest: rsp_guest_numeric_k$(NC_KERNEL_STAGE).z64
$(BUILD_DIR)/rsp_guest_numeric_k$(NC_KERNEL_STAGE).elf: $(GUEST_OBJ)
$(BUILD_DIR)/crash_recovery.o: $(ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: $(ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
