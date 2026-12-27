N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
SOURCE_DIR := .
BUILD_DIR := obj
N64_ROM_TITLE = "T64 Q8 PI Capture"
N64_ROM_SAVETYPE =
include $(N64_INST)/include/n64.mk

T64_BUILD_SHA ?= $(shell git -C $(SOURCE_DIR) rev-parse --short=8 HEAD)
CFLAGS += -DT64_BUILD_SHA=\"$(T64_BUILD_SHA)\"
HOST_CC ?= cc
HOST_CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror
ROMS = q8_pi_capture.z64 q8_pi_capture_image_c.z64
PHASE_ROM = q8_pi_capture_phase_image_c.z64
MIXED_ROM = q8_pi_capture_mixed_image_c.z64
ANCHOR_ROM = q8_pi_capture_anchor_image_c.z64
DITHER_ROM = q8_pi_capture_dither_image_c.z64
HOLDOUT_ROM = q8_pi_capture_holdout_image_c.z64
ALL_ROMS = $(ROMS) $(PHASE_ROM) $(MIXED_ROM) $(ANCHOR_ROM) $(DITHER_ROM) $(HOLDOUT_ROM)
COMMON = $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/t64_status_romfs.o

.PHONY: all test
all: $(ROMS)

# The packer's offset excludes the 4 KiB boot header. ROM offset is 0x60000.
$(ALL_ROMS): %.z64: $(BUILD_DIR)/%.elf $(BUILD_DIR)/payload.bin $(SOURCE_DIR)/Makefile
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o $(dir $<) -c 0 $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym --offset 389120 $(BUILD_DIR)/payload.bin

$(BUILD_DIR)/q8_pi_capture.elf: $(BUILD_DIR)/q8_pi_capture.o $(COMMON)
$(BUILD_DIR)/q8_pi_capture_image_c.elf: $(BUILD_DIR)/q8_pi_capture_image_c.o $(COMMON)
$(PHASE_ROM): N64_ROM_TITLE = "T64 Q8 PI Phase"
$(BUILD_DIR)/q8_pi_capture_phase_image_c.elf: $(BUILD_DIR)/q8_pi_capture_phase_image_c.o $(COMMON)
$(MIXED_ROM): N64_ROM_TITLE = "T64 Q8 PI Mixed"
$(BUILD_DIR)/q8_pi_capture_mixed_image_c.elf: $(BUILD_DIR)/q8_pi_capture_mixed_image_c.o $(COMMON)
$(ANCHOR_ROM): N64_ROM_TITLE = "T64 Q8 PI Anchor"
$(BUILD_DIR)/q8_pi_capture_anchor_image_c.elf: $(BUILD_DIR)/q8_pi_capture_anchor_image_c.o $(COMMON)
$(DITHER_ROM): N64_ROM_TITLE = "T64 Q8 PI Dither"
$(BUILD_DIR)/q8_pi_capture_dither_image_c.elf: $(BUILD_DIR)/q8_pi_capture_dither_image_c.o $(COMMON)
$(HOLDOUT_ROM): N64_ROM_TITLE = "T64 Q8 PI Holdout"
$(BUILD_DIR)/q8_pi_capture_holdout_image_c.elf: $(BUILD_DIR)/q8_pi_capture_holdout_image_c.o $(COMMON)
$(addprefix $(BUILD_DIR)/,$(addsuffix .elf,$(basename $(ALL_ROMS)))): LDFLAGS += --wrap=debug_assert_func_f

$(BUILD_DIR)/q8_pi_capture.o: $(SOURCE_DIR)/q8_pi_capture.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/q8_pi_capture_image_c.o: $(SOURCE_DIR)/q8_pi_capture.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DQ8PI_IMAGE_C -c $< -o $@

$(BUILD_DIR)/q8_pi_capture_phase_image_c.o: $(SOURCE_DIR)/q8_pi_capture.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DQ8PI_IMAGE_C -DQ8PI_PHASE_CONTROL -c $< -o $@

$(BUILD_DIR)/q8_pi_capture_mixed_image_c.o: $(SOURCE_DIR)/q8_pi_capture.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DQ8PI_IMAGE_C -DQ8PI_PHASE_CONTROL -DQ8PI_MIXED_PHASE -c $< -o $@

$(BUILD_DIR)/q8_pi_capture_anchor_image_c.o: $(SOURCE_DIR)/q8_pi_capture.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DQ8PI_IMAGE_C -DQ8PI_PHASE_CONTROL -DQ8PI_MIXED_PHASE -DQ8PI_PHASE_ANCHOR -c $< -o $@

$(BUILD_DIR)/q8_pi_capture_dither_image_c.o: $(SOURCE_DIR)/q8_pi_capture.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DQ8PI_IMAGE_C -DQ8PI_PHASE_CONTROL -DQ8PI_MIXED_PHASE -DQ8PI_PHASE_ANCHOR -DQ8PI_PHASE_DITHER -c $< -o $@

$(BUILD_DIR)/q8_pi_capture_holdout_image_c.o: $(SOURCE_DIR)/q8_pi_capture.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DQ8PI_IMAGE_C -DQ8PI_PHASE_CONTROL -DQ8PI_MIXED_PHASE -DQ8PI_PHASE_ANCHOR -DQ8PI_HOLDOUT -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: $(SOURCE_DIR)/../crash_recovery.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/sc64aux.o: $(SOURCE_DIR)/../sc64aux.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/t64_status_romfs.o: $(SOURCE_DIR)/../common/t64_status.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DT64_STATUS_FONTS_ROMFS -c $< -o $@

$(BUILD_DIR)/payload.bin: $(SOURCE_DIR)/payload.py
	@mkdir -p $(@D)
	python3 $< generate $@

test: $(BUILD_DIR)/q8_pi_capture_host $(BUILD_DIR)/payload.bin $(ROMS)
	$(BUILD_DIR)/q8_pi_capture_host $(BUILD_DIR)/payload.bin
	python3 $(SOURCE_DIR)/payload.py verify $(ROMS)

$(BUILD_DIR)/q8_pi_capture_host: $(SOURCE_DIR)/q8_pi_capture.c
	@mkdir -p $(@D)
	$(HOST_CC) $(HOST_CFLAGS) $< -o $@

-include $(wildcard $(BUILD_DIR)/*.d)
