ifeq ($(strip $(N64_INST)),)
$(error Set N64_INST to the native libdragon installation prefix)
endif
BUILD_DIR ?= build
N64_MKDFS_ROOT = $(BUILD_DIR)/fsroot
N64_ROM_TITLE = "T64 Graphics Interleave"
N64_ROM_ELFCOMPRESS = 0
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"
.PHONY: all clean verify-oracle
all: t64_graphics_interleave.z64
cases_gen.h expected_data.json: generate_cases.py ../../../codesign/graphics_interleave_v1/predictions_frozen_v1.json
	python3 generate_cases.py
t64_graphics_interleave.z64: $(BUILD_DIR)/t64_graphics_interleave.elf $(BUILD_DIR)/t64_graphics_interleave.dfs
$(BUILD_DIR)/t64_graphics_interleave.dfs: $(BUILD_DIR)/fsroot/gfx_pi.bin
$(BUILD_DIR)/fsroot/gfx_pi.bin:
	@mkdir -p $(dir $@)
	python3 -c "from pathlib import Path;Path('$@').write_bytes(b'\x5a' * (256*1024))"
$(BUILD_DIR)/main.o: main.c cases_gen.h ri_identity_v1.h ../crash_recovery.h ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -o $@ $<
$(BUILD_DIR)/t64_graphics_interleave.elf: $(OBJS)
verify-oracle:
	python3 generate_cases.py
	python3 -m unittest -v test_probe_contract.py
clean:
	rm -rf build t64_graphics_interleave.z64


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<