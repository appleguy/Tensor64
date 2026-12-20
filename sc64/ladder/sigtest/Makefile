N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk
all: sigtest.z64
$(BUILD_DIR)/sigtest.elf: $(BUILD_DIR)/sigtest.o
sigtest.z64: N64_ROM_TITLE = "T64 sigmoid test"
