N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = build
include $(N64_INST)/include/n64.mk
all: ladder.z64
$(BUILD_DIR)/ladder.elf: $(BUILD_DIR)/ladder.o $(BUILD_DIR)/sc64aux.o
ladder.z64: N64_ROM_TITLE = "T64 PI ladder"
