# Needs beside it: n1_map.h (gen_map.py), n64bin.h, rsp_l1w4r.S, rsp_route.S, inc/fatfs, obj/{options,exact,fast}.inc
N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
N64_CFLAGS += -O2 -ffp-contract=off
include $(N64_INST)/include/n64.mk
# n64.mk sets -ffast-math; its reciprocal division changes the last bit and breaks the checksums
N64_CFLAGS += -fno-fast-math -ffp-contract=off -fno-math-errno -Wno-unused-function -Wno-unused-variable -Wno-misleading-indentation
export CPATH := $(CURDIR):$(CURDIR)/inc
all: layer.z64 token.z64 romcheck.z64
$(BUILD_DIR)/romcheck.elf: $(BUILD_DIR)/romcheck.o
romcheck.z64: N64_ROM_TITLE = "T64 romcheck"
$(BUILD_DIR)/layer.elf: $(BUILD_DIR)/layer.o
$(BUILD_DIR)/token.elf: $(addprefix $(BUILD_DIR)/,token.o rsp_l1w4r.o rsp_route.o)
layer.z64: N64_ROM_TITLE = "T64 N1 layer"
token.z64: N64_ROM_TITLE = "T64 N1 token"
