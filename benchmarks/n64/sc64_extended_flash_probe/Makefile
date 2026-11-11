PROJECT_ROOT ?= ../../..
BUILD_DIR ?= build
PROBE_SRC ?= main.c
TARGET = sc64_extended_flash_probe
N64_ROM_TITLE = "T64 Flash PI"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
CFLAGS += -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"
all: $(TARGET).z64
$(TARGET).z64: $(BUILD_DIR)/$(TARGET).elf
$(BUILD_DIR)/$(TARGET).elf: $(OBJS)
$(BUILD_DIR)/main.o: $(PROBE_SRC)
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