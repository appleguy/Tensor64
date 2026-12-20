N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk
export CPATH := $(CURDIR):$(CURDIR)/inc
all: rdbench.z64
$(BUILD_DIR)/rdbench.elf: $(addprefix $(BUILD_DIR)/,rdbench.o sc64aux.o rsp_l1w4r.o)
rdbench.z64: N64_ROM_TITLE = "T64 rdbench"
