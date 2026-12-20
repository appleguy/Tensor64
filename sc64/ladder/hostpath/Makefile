N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk
export CPATH := $(CURDIR)
all: hostpath.z64
$(BUILD_DIR)/hostpath.elf: $(addprefix $(BUILD_DIR)/,hostpath.o)
hostpath.z64: N64_ROM_TITLE = "T64 hostpath"
