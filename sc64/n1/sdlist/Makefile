# build on mac.local next to the bustest files (sc64aux, fatfs headers); probe.c and ../sdlist.h copied flat
export CPATH := $(CURDIR):$(CURDIR)/inc
N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = build
include $(N64_INST)/include/n64.mk
all: probe.z64
$(BUILD_DIR)/probe.elf: $(BUILD_DIR)/probe.o $(BUILD_DIR)/sc64aux.o
probe.z64: N64_ROM_TITLE = "T64 sd probe"
