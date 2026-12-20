N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk
all: idle.z64
$(BUILD_DIR)/idle.elf: $(BUILD_DIR)/idle.o
idle.z64: N64_ROM_TITLE = "T64 idle"
