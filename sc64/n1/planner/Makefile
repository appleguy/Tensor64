# build on mac.local from one flat folder: measure.c, rsp_bwgen.S, ../sdlist.h, benchmarks/n64/{crash_recovery,sc64aux}.[ch], hardware_telemetry.h, inc/ (fatfs headers)
export CPATH := $(CURDIR):$(CURDIR)/inc
N64_INST ?= $(HOME)/.local/share/n64-toolchain
ifeq ($(CPU_RI),1)
BUILD_DIR = build_ri
ROM = measure-ri.z64
else
BUILD_DIR = build
ROM = measure.z64
endif
include $(N64_INST)/include/n64.mk
ifeq ($(CPU_RI),1)
$(BUILD_DIR)/measure.o: CFLAGS += -DPLANNER_CPU_RI
endif
all: $(ROM)
$(BUILD_DIR)/$(ROM:.z64=.elf): $(addprefix $(BUILD_DIR)/,measure.o rsp_bwgen.o crash_recovery.o sc64aux.o)
measure.z64: N64_ROM_TITLE = "T64 planner meas"
measure-ri.z64: N64_ROM_TITLE = "T64 CPU RI probe"
