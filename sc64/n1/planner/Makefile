# build on mac.local from one flat folder: measure.c, rsp_bwgen.S, ../sdlist.h, benchmarks/n64/{crash_recovery,sc64aux}.[ch], hardware_telemetry.h, inc/ (fatfs headers)
export CPATH := $(CURDIR):$(CURDIR)/inc
N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR = build
include $(N64_INST)/include/n64.mk
all: measure.z64
$(BUILD_DIR)/measure.elf: $(addprefix $(BUILD_DIR)/,measure.o rsp_bwgen.o crash_recovery.o sc64aux.o)
measure.z64: N64_ROM_TITLE = "T64 planner meas"
