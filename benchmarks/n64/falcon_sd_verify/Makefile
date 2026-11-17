ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
PROJECT_ROOT ?= ../../..
BUILD_DIR ?= build
ifeq ($(strip $(BANK_LBA)$(BANK_BYTES)$(BANK_SHA256)),)
$(error BANK_LBA, BANK_BYTES and BANK_SHA256 are required)
endif
N64_ROM_TITLE = "T64 Falcon SD verify"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
CFLAGS += -DT64_BUILD_SHA=\"$(shell git -C $(PROJECT_ROOT) rev-parse --short=8 HEAD 2>/dev/null || printf unknown)\" \
	-I$(PROJECT_ROOT)/benchmarks/n64 -I$(PROJECT_ROOT)/experiments/neural_composer/n64 \
	-O2 -fno-fast-math \
	-DBANK_LBA=$(BANK_LBA) -DBANK_BYTES=$(BANK_BYTES) -DBANK_SHA256='"$(BANK_SHA256)"'
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sha256.o $(BUILD_DIR)/sc64aux.o \
	$(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o
.PHONY: all
all: falcon_sd_verify.z64
falcon_sd_verify.z64: $(BUILD_DIR)/falcon_sd_verify.elf
$(BUILD_DIR)/falcon_sd_verify.elf: $(OBJS)
$(BUILD_DIR)/main.o: main.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: $(PROJECT_ROOT)/benchmarks/n64/sc64aux.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/t64_status.o: $(PROJECT_ROOT)/benchmarks/n64/common/t64_status.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sha256.o: $(PROJECT_ROOT)/experiments/neural_composer/n64/sha256.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
-include $(wildcard $(BUILD_DIR)/*.d)
