N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
BUILD_DIR := obj
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 RDP TLUT"
CFLAGS += -O2
include $(N64_INST)/include/n64.mk

all: rdp_tlut_dequant_probe.z64
$(BUILD_DIR)/rdp_tlut_dequant_probe.elf: $(BUILD_DIR)/main.o

test: all
	python3 test_tlut.py

clean:
	rm -rf $(BUILD_DIR) *.z64

.PHONY: all test clean
