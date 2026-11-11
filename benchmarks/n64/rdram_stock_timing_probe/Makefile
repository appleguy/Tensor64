ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

BUILD_DIR ?= build
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
N64_ROM_TITLE = "T64 RDRAM Stock Timing"
N64_ROM_ELFCOMPRESS = 0
T64_RDSTOCK_BUILD_ID ?= unbuilt
PI_ASSET_BYTES = 327680

CFLAGS += -I. -I$(BUILD_DIR) -DT64_RDSTOCK_BUILD_ID='"$(T64_RDSTOCK_BUILD_ID)"'

include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f

OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"

.PHONY: all clean generate_cases
all: t64_rdram_stock_probe.z64

generate_cases: gen_cases.py
	@mkdir -p $(BUILD_DIR)
	python3 gen_cases.py --outdir $(BUILD_DIR)

$(BUILD_DIR)/cases_gen.h $(BUILD_DIR)/case_list.json: generate_cases

t64_rdram_stock_probe.z64: $(BUILD_DIR)/t64_rdram_stock_probe.elf $(BUILD_DIR)/t64_rdram_stock_probe.dfs

$(BUILD_DIR)/t64_rdram_stock_probe.dfs: $(BUILD_DIR)/fsroot/stock_pi.bin

$(BUILD_DIR)/fsroot/stock_pi.bin: ../gen_pi_payload.py
	@mkdir -p $(dir $@)
	python3 $< $@ --size $(PI_ASSET_BYTES)

$(BUILD_DIR)/main.o: main.c $(BUILD_DIR)/cases_gen.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/t64_rdram_stock_probe.elf: $(OBJS)

clean:
	rm -rf build t64_rdram_stock_probe.z64


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<