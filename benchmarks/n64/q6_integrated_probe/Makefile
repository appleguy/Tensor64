N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
BUILD_DIR := obj
HOST_CC ?= cc
CFLAGS += -I. -I.. -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE =
N64_ROM_TITLE = "T64 Q6 integrated"
LDFLAGS += --wrap=debug_assert_func_f -e,t64_stack_entry
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
OBJS = obj/main.o obj/t64_stack_entry.o obj/rsp_multipos_q6.o obj/crash_recovery.o obj/sc64aux.o
OBJS += $(BUILD_DIR)/t64_status.o
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"
.PHONY: all host-check manifest
all: q6_integrated.z64

obj/input-generator: generate_inputs.c contract.h q6_contract.h
	@mkdir -p obj
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror generate_inputs.c -o $@
oracle_generated.h: obj/input-generator
	obj/input-generator obj/weights.bin oracle.json oracle_generated.h
build_id.h: main.c contract.h q6_contract.h rsp_multipos_q6.S oracle_generated.h Makefile build.py preregistration.json verify_capture.py state_comparator.py test_probe.py test_physical_runner.py dry_run.py CONSOLE_RECIPE.md run_receipt.template.json DESIGN.md
	python3 build.py identity
obj/main.o: main.c contract.h oracle_generated.h build_id.h
	@mkdir -p obj
	$(CC) $(CFLAGS) -c $< -o $@
obj/t64_stack_entry.o: ../rdram_ras_probe/t64_stack_entry.S
	@mkdir -p obj
	$(CC) $(ASFLAGS) -c $< -o $@
obj/crash_recovery.o: ../crash_recovery.c
	@mkdir -p obj
	$(CC) $(CFLAGS) -c $< -o $@
obj/sc64aux.o: ../sc64aux.c
	@mkdir -p obj
	$(CC) $(CFLAGS) -c $< -o $@
obj/rsp_multipos_q6.o: rsp_multipos_q6.S
obj/q6_integrated.elf: $(OBJS)
q6_integrated.z64: obj/q6_integrated_base.elf
	$(MAKE) q6_integrated_base.z64
	python3 build.py package q6_integrated_base.z64 $@
q6_integrated_base.z64: obj/q6_integrated_base.elf
obj/q6_integrated_base.elf: $(OBJS)

host-check: oracle_generated.h
	python3 -m unittest -v test_probe
	python3 -m unittest -v test_physical_runner
manifest: all
	python3 build.py receipt
-include $(wildcard obj/*.d)


$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	$(CC) $(N64_CFLAGS) $(CFLAGS) -c -o $@ $<