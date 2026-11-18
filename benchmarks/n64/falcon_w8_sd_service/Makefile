N64_ROM_TITLE = "T64 Falcon SD16 Service"
N64_ROM_ELFCOMPRESS = 0
BUILD_DIR ?= build
PYTHON ?= python3
PLAN ?= ../../../codesign/event_sim/falcon_w8_calibration_cases_receipt.json

include $(N64_INST)/include/n64.mk

.PHONY: all
all: falcon_w8_sd_service.z64

$(BUILD_DIR)/cases.h: gen_cases.py $(PLAN)
	@mkdir -p $(dir $@)
	$(PYTHON) gen_cases.py $(PLAN) > $@.tmp
	mv $@.tmp $@

$(BUILD_DIR)/main.o: main.c $(BUILD_DIR)/cases.h
	$(CC) $(CFLAGS) -I$(BUILD_DIR) -c $< -o $@

$(BUILD_DIR)/falcon_w8_sd_service.elf: $(BUILD_DIR)/main.o

.DELETE_ON_ERROR:
