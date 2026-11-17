ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

PROJECT_ROOT ?= ../../..
BUILD_DIR ?= build
MONAD_WINDOW ?= 32
MONAD_BANK_LBA ?= 9600000
MONAD_RUN_ID ?= 1

N64_ROM_TITLE = "T64 Monad FP32"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
CFLAGS += -I. -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math -ffp-contract=off \
	-DMONAD_WINDOW=$(MONAD_WINDOW) -DMONAD_BANK_LBA=$(MONAD_BANK_LBA) -DMONAD_RUN_ID=$(MONAD_RUN_ID)u

include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/fp32_monad.o \
	$(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all clean
all: monad_fp32_rom.z64
monad_fp32_rom.z64: $(BUILD_DIR)/monad_fp32_rom.elf
$(BUILD_DIR)/monad_fp32_rom.elf: $(OBJS)

$(BUILD_DIR)/main.o: main.c prompt.h ../monad57m/fp32_monad.h
	@mkdir -p $(dir $@)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/fp32_monad.o: ../monad57m/fp32_monad.c ../monad57m/fp32_monad.h ../monad57m/monad_rope_table.h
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
	rm -rf $(BUILD_DIR) monad_fp32_rom.z64
-include $(wildcard $(BUILD_DIR)/*.d)
