N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
SOURCE_DIR := $(CURDIR)
BUILD_DIR := obj
ifeq ($(RLP_EMU_SMOKE),1)
CFLAGS += -DRLP_EMU_SMOKE=1
endif
ifeq ($(RLP_EMU_FULL_FOOTPRINT),1)
CFLAGS += -DRLP_EMU_FULL_FOOTPRINT=1
endif
CFLAGS += -I$(BUILD_DIR) -I$(SOURCE_DIR) -I$(SOURCE_DIR)/q6_integrated_probe -O2 -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 route locality"
LDFLAGS += --wrap=debug_assert_func_f -e,t64_stack_entry
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
OBJS = obj/guest.o obj/t64_stack_entry.o obj/rsp_multipos_q6.o obj/crash_recovery.o obj/sc64aux.o
.PHONY: all
all: route_locality_base.z64
obj/guest.o: guest.c route_locality.h obj/route_expected.h
obj/t64_stack_entry.o: t64_stack_entry.S
obj/t64_stack_entry.o: ; @mkdir -p obj; $(CC) $(ASFLAGS) -c $< -o $@
obj/crash_recovery.o: crash_recovery.c
obj/crash_recovery.o: ; @mkdir -p obj; $(CC) $(CFLAGS) -c $< -o $@
obj/sc64aux.o: sc64aux.c
obj/sc64aux.o: ; @mkdir -p obj; $(CC) $(CFLAGS) -c $< -o $@
obj/rsp_multipos_q6.o: rsp_multipos_q6.S
obj/route_locality_base.elf: $(OBJS)
route_locality_base.z64: obj/route_locality_base.elf
-include $(wildcard obj/*.d)
