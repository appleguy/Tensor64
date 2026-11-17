ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

PROJECT_ROOT ?= ../../..
BUILD_DIR ?= build
FALCON_BANK_LBA ?= 10000000
FALCON_RUN_ID ?= 1

N64_ROM_TITLE = "T64 Falcon FP32"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
CFLAGS += -I. -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off -DFALCON_BANK_LBA=$(FALCON_BANK_LBA) -DFALCON_RUN_ID=$(FALCON_RUN_ID)u

include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/fp32_falcon.o \
	$(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all clean
all: falcon_fp32_rom.z64
falcon_fp32_rom.z64: $(BUILD_DIR)/falcon_fp32_rom.elf
$(BUILD_DIR)/falcon_fp32_rom.elf: $(OBJS)

$(BUILD_DIR)/main.o: main.c prompt.h ../falcon_h1_90m_fp32/fp32_falcon.h
	@mkdir -p $(dir $@)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/fp32_falcon.o: ../falcon_h1_90m_fp32/fp32_falcon.c ../falcon_h1_90m_fp32/fp32_falcon.h ../falcon_h1_90m_fp32/falcon_rope_table.h
	@mkdir -p $(dir $@)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<

clean:
	rm -rf $(BUILD_DIR) falcon_fp32_rom.z64
-include $(wildcard $(BUILD_DIR)/*.d)
