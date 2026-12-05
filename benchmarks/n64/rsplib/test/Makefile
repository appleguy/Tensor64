# Bit-exactness ROM: every plan, both shells.  Build where the toolchain and
# the T64TIL03 pack are (mac.local).  Run with run_ares.py (functional only).
N64_INST ?= $(HOME)/.local/share/n64-toolchain
export N64_INST
BUILD_DIR := obj
N64_ROM_ELFCOMPRESS = 0
N64_ROM_TITLE = "T64 rsplib"
TIL03 ?= $(HOME)/T64-build/pebble-work-20261201/pack.gptq.til03.t64
PB := ../../pebble25_rsp_v2
GEN := gen

CFLAGS += -I. -I.. -I../loader -I../.. -I$(GEN) -I$(PB) -O2 -fno-fast-math -ffp-contract=off
RSPASFLAGS += -I../abi -I.. -I$(GEN)/blocks
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
LDFLAGS += -e,t64_stack_entry
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
.DEFAULT_GOAL := all

$(GEN)/rspq_objs.mk: ../rsplib.py ../registry.json ../plans.json $(wildcard ../drivers/*.inc ../shell/*.S ../abi/*.inc ../kernels/*.inc) ../../rsp/pebble_tile_gemv_v2.S
	N64_INST=$(N64_INST) PYTHONDONTWRITEBYTECODE=1 python3 ../rsplib.py build --out $(GEN)
include $(GEN)/rspq_objs.mk

OBJS = $(BUILD_DIR)/t64_stack_entry.o $(BUILD_DIR)/main.o $(BUILD_DIR)/rsplib_seq.o \
       $(BUILD_DIR)/pebble_v2_coef.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o \
       $(BUILD_DIR)/t64_status.o $(BUILD_DIR)/scan_fixture.o \
       $(addprefix $(BUILD_DIR)/$(GEN)/,$(addsuffix .o,$(RSPLIB_OVL)))

.PHONY: all
all: rsplib_test.z64
rsplib_test.z64: $(BUILD_DIR)/rsplib_test.elf
$(BUILD_DIR)/rsplib_test.elf: $(OBJS)

pebble_v2_fixture.h: $(PB)/gen_v2_fixture.py
	PYTHONDONTWRITEBYTECODE=1 python3 $< --til03 $(TIL03) --out $@ --groups 2 --blocks 7

$(GEN)/scan_fixture.h $(GEN)/scan_fixture.bin: gen_scan_fixture.py
	@mkdir -p $(GEN)
	PYTHONDONTWRITEBYTECODE=1 python3 $< --out $(GEN)

$(BUILD_DIR)/scan_fixture.o: scan_fixture.S $(GEN)/scan_fixture.bin
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

define cc
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@
endef
$(BUILD_DIR)/main.o: main.c pebble_v2_fixture.h $(GEN)/scan_fixture.h $(GEN)/rspq_objs.mk ; $(cc)
$(BUILD_DIR)/rsplib_seq.o: ../loader/rsplib_seq.c ../loader/rsplib_seq.h ../abi/rsplib_abi.inc ; $(cc)
$(BUILD_DIR)/pebble_v2_coef.o: $(PB)/pebble_v2_coef.c ; $(cc)
$(BUILD_DIR)/sc64aux.o: ../../sc64aux.c ; $(cc)
$(BUILD_DIR)/crash_recovery.o: ../../crash_recovery.c ; $(cc)
$(BUILD_DIR)/t64_status.o: ../../common/t64_status.c ; $(cc)
$(BUILD_DIR)/t64_stack_entry.o: ../../rdram_ras_probe/t64_stack_entry.S
	@mkdir -p $(dir $@)
	$(CC) -c $(ASFLAGS) -o $@ $<

-include $(wildcard $(BUILD_DIR)/*.d)
