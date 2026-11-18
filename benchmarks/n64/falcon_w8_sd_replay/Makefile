N64_ROM_TITLE = "T64 Falcon SD Replay"
N64_ROM_ELFCOMPRESS = 0
BUILD_DIR ?= build
PYTHON ?= python3
PLAN ?= ../../../codesign/event_sim/falcon_w8_stream_replay_receipt.json

include $(N64_INST)/include/n64.mk

.PHONY: all
all: falcon_w8_sd_replay.z64

$(BUILD_DIR)/plan.h: gen_plan.py $(PLAN) $(TRACE)
	@mkdir -p $(dir $@)
	$(PYTHON) gen_plan.py "$(TRACE)" "$(PLAN)" > $@.tmp
	mv $@.tmp $@

$(BUILD_DIR)/main.o: main.c $(BUILD_DIR)/plan.h
	$(CC) $(CFLAGS) -I$(BUILD_DIR) -c $< -o $@

$(BUILD_DIR)/falcon_w8_sd_replay.elf: $(BUILD_DIR)/main.o

.DELETE_ON_ERROR:
