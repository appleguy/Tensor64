# build on mac.local from one flat folder: measure.c, rsp_bwgen.S, ../sdlist.h, benchmarks/n64/{crash_recovery,sc64aux}.[ch], hardware_telemetry.h, inc/ (fatfs headers)
# CPU_FPU=1 also uses cpu_fpu.c and fpu_kernels.S.
export CPATH := $(CURDIR):$(CURDIR)/inc
N64_INST ?= $(HOME)/.local/share/n64-toolchain
ifeq ($(CPU_FPU),1)
BUILD_DIR = build_fpu
ROM = measure-fpu.z64
else ifeq ($(CPU_RI),1)
BUILD_DIR = build_ri
ROM = measure-ri.z64
else
BUILD_DIR = build
ROM = measure.z64
endif
include $(N64_INST)/include/n64.mk
ifeq ($(CPU_FPU),1)
$(BUILD_DIR)/measure.o: CFLAGS += -DPLANNER_CPU_RI -DPLANNER_CPU_FPU
FPU_OBJECTS = $(addprefix $(BUILD_DIR)/,cpu_fpu.o fpu_kernels.o)
else ifeq ($(CPU_RI),1)
$(BUILD_DIR)/measure.o: CFLAGS += -DPLANNER_CPU_RI
endif
all: $(ROM)
$(BUILD_DIR)/$(ROM:.z64=.elf): $(addprefix $(BUILD_DIR)/,measure.o rsp_bwgen.o crash_recovery.o sc64aux.o) $(FPU_OBJECTS)
measure.z64: N64_ROM_TITLE = "T64 planner meas"
measure-ri.z64: N64_ROM_TITLE = "T64 CPU RI probe"
measure-fpu.z64: N64_ROM_TITLE = "T64 VR4300 FPU probe"
