N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk
export CPATH := $(CURDIR)
all: mbench.z64
$(BUILD_DIR)/mbench.elf: $(addprefix $(BUILD_DIR)/,mbench.o sc64aux.o rsp_l1w4.o rsp_l1w4s.o)
mbench.z64: N64_ROM_TITLE = "T64 N1 bench"
