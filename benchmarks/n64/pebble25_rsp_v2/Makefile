N64_INST ?= /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export N64_INST
PROJECT_ROOT := ../../..
BUILD_DIR := obj_v2
N64_ROM_ELFCOMPRESS = 0
N64_ROM_SAVETYPE = sram256k
N64_ROM_TITLE = "T64 Pebble RSP v2"
HOST_CC ?= cc

# T64TIL03 pack produced from the GPTQ base pack:
#   python3 ../../scripts/pebble_tile_repack.py --pack pack.base.gptq.t64p --out pack.gptq.tiles.t64
#   python3 ../../scripts/pebble_gemv_v2.py pack --tiles pack.gptq.tiles.t64 --out pack.gptq.til03.t64
TIL03 ?= $(HOME)/T64-build/pebble-work-20261201/pack.gptq.til03.t64
GROUPS ?= 2
# 7 blocks: 6-bit blocks are 400 B, and 7*400 B of block staging plus the
# 0x220 B saved state (coef + scratch + output planes + loop vars) fits the
# 0x420..0x1000 DMEM window; 8 blocks would need 0x10A0.
BLOCKS ?= 7

CFLAGS += -I. -I.. -I../kernels -O2 -fno-fast-math -ffp-contract=off
RSPASFLAGS += -I$(BUILD_DIR) -I../rsp
include $(N64_INST)/include/n64.mk
LDFLAGS += --wrap=debug_assert_func_f
LDFLAGS += -e,t64_stack_entry
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off

OBJS = $(BUILD_DIR)/t64_stack_entry.o $(BUILD_DIR)/main_v2.o \
       $(BUILD_DIR)/pebble_v2_wrap.o $(BUILD_DIR)/pebble_v2_coef.o \
       $(BUILD_DIR)/pebble_v2_tile.o \
       $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o \
       $(BUILD_DIR)/rsp_pebble_tile_v2_b4.o $(BUILD_DIR)/rsp_pebble_tile_v2_b5.o \
       $(BUILD_DIR)/rsp_pebble_tile_v2_b6.o

.PHONY: all fixture host-check clean probe
all: pebble_v2_ares.z64

probe: pebble_v2_probe.z64
pebble_v2_probe.z64: $(BUILD_DIR)/pebble_v2_probe.elf
$(BUILD_DIR)/pebble_v2_probe.elf: $(BUILD_DIR)/main_probe.o $(BUILD_DIR)/t64_stack_entry.o \
    $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/t64_status.o
$(BUILD_DIR)/main_probe.o: main_probe.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

pebble_v2_ares.z64: $(BUILD_DIR)/pebble_v2_ares.elf
$(BUILD_DIR)/pebble_v2_ares.elf: $(OBJS)

fixture: pebble_v2_fixture.h

pebble_v2_fixture.h: gen_v2_fixture.py
	python3 gen_v2_fixture.py --til03 $(TIL03) --out $@ --groups $(GROUPS) --blocks $(BLOCKS)

$(BUILD_DIR)/main_v2.o: main_v2.c pebble_v2_fixture.h pebble_v2_wrap.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/pebble_v2_wrap.o: pebble_v2_wrap.c pebble_v2_wrap.h pebble_v2_coef.h pebble_v2_tile.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/pebble_v2_coef.o: pebble_v2_coef.c pebble_v2_coef.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/pebble_v2_tile.o: pebble_v2_tile.c pebble_v2_tile.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/t64_stack_entry.o: ../rdram_ras_probe/t64_stack_entry.S
	@mkdir -p $(dir $@)
	$(CC) -c $(ASFLAGS) -o $@ $<

$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

# One overlay per bit width: the validated kernel entry is sliced verbatim and
# its terminal `break` becomes `jr ra; nop` (the kernel file is not edited).
$(BUILD_DIR)/pebble_tile_gemv_v2_b4_rspq.inc: ../rsp/pebble_tile_gemv_v2.S extract_v2_slice.py
	@mkdir -p $(dir $@)
	python3 extract_v2_slice.py --kernel $< --entry .Lentry4v2 --out $@

$(BUILD_DIR)/pebble_tile_gemv_v2_b5_rspq.inc: ../rsp/pebble_tile_gemv_v2.S extract_v2_slice.py
	@mkdir -p $(dir $@)
	python3 extract_v2_slice.py --kernel $< --entry .Lentry5v2 --out $@

$(BUILD_DIR)/pebble_tile_gemv_v2_b6_rspq.inc: ../rsp/pebble_tile_gemv_v2.S extract_v2_slice.py
	@mkdir -p $(dir $@)
	python3 extract_v2_slice.py --kernel $< --entry .Lentry6v2 --out $@

$(BUILD_DIR)/rsp_pebble_tile_v2_b4.o: rsp_pebble_tile_v2_b4.S rsp_pebble_tile_v2_body.inc $(BUILD_DIR)/pebble_tile_gemv_v2_b4_rspq.inc
$(BUILD_DIR)/rsp_pebble_tile_v2_b5.o: rsp_pebble_tile_v2_b5.S rsp_pebble_tile_v2_body.inc $(BUILD_DIR)/pebble_tile_gemv_v2_b5_rspq.inc
$(BUILD_DIR)/rsp_pebble_tile_v2_b6.o: rsp_pebble_tile_v2_b6.S rsp_pebble_tile_v2_body.inc $(BUILD_DIR)/pebble_tile_gemv_v2_b6_rspq.inc

host-check: pebble_v2_fixture.h
	@mkdir -p $(BUILD_DIR)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -I. \
	  host_ref_v2.c pebble_v2_tile.c -o $(BUILD_DIR)/host_ref_v2
	$(BUILD_DIR)/host_ref_v2

clean:
	rm -f $(BUILD_DIR)/*.o $(BUILD_DIR)/*.d $(BUILD_DIR)/*.elf

-include $(wildcard $(BUILD_DIR)/*.d)
