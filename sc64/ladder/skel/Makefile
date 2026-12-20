N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = obj
include $(N64_INST)/include/n64.mk
export CPATH := $(CURDIR):$(CURDIR)/inc
all: skel.z64
$(BUILD_DIR)/skel.elf: $(addprefix $(BUILD_DIR)/,skel.o sc64aux.o rsp_l1w4r.o)
skel.z64: N64_ROM_TITLE = "T64 skel"
