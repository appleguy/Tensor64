N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk
all: kbench2.z64
$(BUILD_DIR)/kbench2.elf: $(BUILD_DIR)/kbench2.o
kbench2.z64: N64_ROM_TITLE = "T64 kaze cpu"
