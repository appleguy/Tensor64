N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk
all: kbench.z64
$(BUILD_DIR)/kbench.elf: $(BUILD_DIR)/kbench.o
kbench.z64: N64_ROM_TITLE = "T64 kaze cache"
