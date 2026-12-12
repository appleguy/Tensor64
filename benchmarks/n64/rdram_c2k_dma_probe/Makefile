N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
SOURCE_DIR := .
BUILD_DIR := obj
N64_MKDFS_ROOT := $(BUILD_DIR)/fsroot
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 R1 DMA v2"
T64_PI_PWD ?= 3
T64_DMA_SMOKE ?= 0
T64_CACHE_PANEL ?= 0
CFLAGS += -DT64_DMA_SMOKE=$(T64_DMA_SMOKE) -DT64_PI_PWD=$(T64_PI_PWD) -I. -I.. -I$(BUILD_DIR) -O3 -Wall -Wno-error=unterminated-string-initialization
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

.PHONY: all
all:
	$(MAKE) -B rdram_c2k_dma_probe.z64
rdram_c2k_dma_probe.z64: $(BUILD_DIR)/rdram_c2k_dma_probe.elf $(BUILD_DIR)/rdram_c2k_dma_probe.dfs
$(BUILD_DIR)/rdram_c2k_dma_probe.elf: $(addprefix $(BUILD_DIR)/,main.o sc64aux.o crash_recovery.o t64_status.o)
$(BUILD_DIR)/rdram_c2k_dma_probe.dfs: $(BUILD_DIR)/fixture.h
$(BUILD_DIR)/fixture.h: gen_cases.py dma-profile
	python3 gen_cases.py $(if $(filter 1,$(T64_CACHE_PANEL)),--cache,)
.PHONY: dma-profile
dma-profile:
$(BUILD_DIR)/main.o: main.c dma-profile ../common/t64_pi_profile.h $(BUILD_DIR)/fixture.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@
