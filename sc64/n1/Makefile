N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
N64_CFLAGS += -O2 -ffp-contract=off
include $(N64_INST)/include/n64.mk
N64_CFLAGS += -Wno-unused-function -Wno-misleading-indentation
all: layer.z64
$(BUILD_DIR)/layer.elf: $(BUILD_DIR)/layer.o
layer.z64: N64_ROM_TITLE = "T64 N1 layer"
