ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
PROJECT_ROOT ?= ../../..
BUILD_DIR ?= build
FALCON_W8_BANK ?= /Volumes/NVM/Tensor64-Private/results/falcon-w8/bank/falcon-w8.bank
FALCON_W8_EXTENTS ?= /Volumes/NVM/Tensor64-Private/results/falcon-w8/bank/extents.json
PAYLOAD_BYTES ?= 16777216
PROBE_LBA ?= $(shell python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['extents'][0]['lba'])" $(FALCON_W8_EXTENTS))

N64_ROM_TITLE = "T64 Falcon DMA"
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot

CFLAGS += -I. -I$(PROJECT_ROOT)/benchmarks/n64 -O2 -fno-fast-math \
	-DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\" \
	-DPROBE_LBA=$(PROBE_LBA)u -DPROBE_PAYLOAD_BYTES=$(PAYLOAD_BYTES)u

include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math

OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o

.PHONY: all clean FORCE
FORCE:
.DEFAULT_GOAL := all
all: falcon_sdram_dma_probe.z64
falcon_sdram_dma_probe.z64: $(BUILD_DIR)/falcon_sdram_dma_probe.elf $(BUILD_DIR)/falcon_sdram_dma_probe.dfs
$(BUILD_DIR)/falcon_sdram_dma_probe.elf: $(OBJS)
$(BUILD_DIR)/falcon_sdram_dma_probe.dfs: $(BUILD_DIR)/fsroot/payload.bin

# Real bank prefix as payload so the DMA moves the same bytes the decoder will.
$(BUILD_DIR)/fsroot/payload.bin: $(FALCON_W8_BANK)
	@mkdir -p $(dir $@)
	head -c $(PAYLOAD_BYTES) "$<" > $@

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
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c $< -o $@

clean:
	rm -rf build *.z64

-include $(wildcard $(BUILD_DIR)/*.d)
