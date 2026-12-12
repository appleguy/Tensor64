ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif

BUILD_DIR ?= build
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
N64_ROM_TITLE = "T64 RDRAM Console Suite"
N64_ROM_ELFCOMPRESS = 0
T64_RDSUITE_BUILD_ID ?= unbuilt-e3fix
T64_SUITE_PWD ?= 3
CFLAGS += -DT64_SUITE_PWD=$(T64_SUITE_PWD)
PI_ASSET_BYTES = 524288

CFLAGS += -I. -I$(BUILD_DIR) -DT64_RDSUITE_BUILD_ID='"$(T64_RDSUITE_BUILD_ID)"'

include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f -e,t64_stack_entry

OBJS = $(BUILD_DIR)/t64_stack_entry.o $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD 2>/dev/null || echo archive)\"

.PHONY: all clean generate_cases
all: t64_rdram_console_suite.z64

generate_cases: gen_cases.py
	@mkdir -p $(BUILD_DIR)
	python3 gen_cases.py --outdir $(BUILD_DIR)

$(BUILD_DIR)/cases_gen.h $(BUILD_DIR)/case_list.json: generate_cases

t64_rdram_console_suite.z64: $(BUILD_DIR)/t64_rdram_console_suite.elf $(BUILD_DIR)/t64_rdram_console_suite.dfs

$(BUILD_DIR)/t64_rdram_console_suite.dfs: $(BUILD_DIR)/fsroot/suite_pi.bin

$(BUILD_DIR)/fsroot/suite_pi.bin: ../gen_pi_payload.py
	@mkdir -p $(dir $@)
	python3 $< $@ --size $(PI_ASSET_BYTES)

$(BUILD_DIR)/main.o: main.c $(BUILD_DIR)/cases_gen.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/t64_stack_entry.o: t64_stack_entry.S
	@mkdir -p $(dir $@)
	$(CC) -c $(ASFLAGS) -o $@ $<

$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<

$(BUILD_DIR)/t64_rdram_console_suite.elf: $(OBJS)

clean:
	rm -rf build t64_rdram_console_suite.z64


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<
