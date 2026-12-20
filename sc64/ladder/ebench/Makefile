N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk
export CPATH := $(CURDIR)
all: ebench.z64
$(BUILD_DIR)/ebench.elf: $(addprefix $(BUILD_DIR)/,ebench.o rsp_l1w4.o rsp_l1w4r.o)
ebench.z64: N64_ROM_TITLE = "T64 epilogue"
