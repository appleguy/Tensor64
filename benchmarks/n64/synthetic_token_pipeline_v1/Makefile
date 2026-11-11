N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
SOURCE_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD_DIR := obj
CFLAGS += -I$(BUILD_DIR) -I$(SOURCE_DIR) -I$(SOURCE_DIR)/../q6_integrated_probe -O2 -fno-fast-math -ffp-contract=off -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD 2>/dev/null || echo 00000000)\"
include $(N64_INST)/include/n64.mk
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 synthetic token"
LDFLAGS += --wrap=debug_assert_func_f -e,t64_stack_entry
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
OBJS = obj/main.o obj/t64_stack_entry.o obj/rsp_multipos_q6.o obj/crash_recovery.o obj/sc64aux.o obj/t64_status.o
.PHONY: all
all: synthetic_token_base.z64
obj/main.o: $(SOURCE_DIR)/main.c $(SOURCE_DIR)/cpu_contract.h obj/stp_plan.h obj/stp_expected.h obj/stp_build_id.h
obj/t64_stack_entry.o: $(SOURCE_DIR)/../rdram_ras_probe/t64_stack_entry.S
obj/t64_stack_entry.o: ; @mkdir -p obj; $(CC) $(ASFLAGS) -c $< -o $@
obj/crash_recovery.o: $(SOURCE_DIR)/../crash_recovery.c
obj/crash_recovery.o: ; @mkdir -p obj; $(CC) $(CFLAGS) -c $< -o $@
obj/sc64aux.o: $(SOURCE_DIR)/../sc64aux.c
obj/sc64aux.o: ; @mkdir -p obj; $(CC) $(CFLAGS) -c $< -o $@
obj/t64_status.o: $(SOURCE_DIR)/../common/t64_status.c $(SOURCE_DIR)/../common/t64_status.h
obj/t64_status.o: ; @mkdir -p obj; $(CC) $(CFLAGS) -c $< -o $@
obj/rsp_multipos_q6.o: $(SOURCE_DIR)/rsp_multipos_q6.S
obj/synthetic_token_base.elf: $(OBJS)
synthetic_token_base.z64: obj/synthetic_token_base.elf
-include $(wildcard obj/*.d)
