N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk
all: sptest.z64
$(BUILD_DIR)/sptest.elf: $(BUILD_DIR)/sptest.o
sptest.z64: N64_ROM_TITLE = "T64 sptest"
