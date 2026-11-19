# Ares-only layout probe for t64_status (no SC64, no console). `make ares` writes PNGs.
N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
BUILD_DIR = build
N64_ROM_TITLE = "T64 TV status UI"
N64_ROM_SAVETYPE = none
N64_ROM_ELFCOMPRESS = 0
FONTS ?= /Volumes/NVM/Tensor64-Private/working/fonts/sf-mono
N64_MKDFS_ROOT = $(BUILD_DIR)/fs
CFLAGS += -I.. -O2 -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS \
	-DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"
include $(N64_INST)/include/n64.mk

OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/t64_status.o
all: tv_status_ui_probe.z64
tv_status_ui_probe.z64: $(BUILD_DIR)/tv_status_ui_probe.dfs
$(BUILD_DIR)/tv_status_ui_probe.dfs: $(BUILD_DIR)/fs/.stamp
$(BUILD_DIR)/fs/.stamp: $(wildcard $(FONTS)/*.bin)
	@mkdir -p $(BUILD_DIR)/fs/fonts/sf-mono
	cp $(FONTS)/*.bin $(BUILD_DIR)/fs/fonts/sf-mono/
	@touch $@
$(BUILD_DIR)/tv_status_ui_probe.elf: $(OBJS)
$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<

OUT ?= /Volumes/NVM/Tensor64-Private/results/tv-status-ui
FRAMES ?= 330,450,690,930
ares: all
	python3 ../../../scripts/ares_frame_grab.py tv_status_ui_probe.z64 --frames $(FRAMES) --out $(OUT)
clean:
	rm -rf $(BUILD_DIR) *.z64
.PHONY: all ares clean
-include $(wildcard $(BUILD_DIR)/*.d)
