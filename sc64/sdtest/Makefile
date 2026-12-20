N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk
export CPATH := $(CURDIR):$(CURDIR)/inc
all: sdtest.z64
$(BUILD_DIR)/sdtest.elf: $(addprefix $(BUILD_DIR)/,sdtest.o sc64aux.o)
sdtest.z64: N64_ROM_TITLE = "T64 sdtest"