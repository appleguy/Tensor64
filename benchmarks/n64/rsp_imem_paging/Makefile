N64_INST ?= /Users/tech/.local/share/n64-toolchain
export N64_INST
.DEFAULT_GOAL := all
SOURCE_DIR := .
BUILD_DIR ?= /Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro
N64_ROM_ELFCOMPRESS = 0
CFLAGS += -I. -I.. -I$(BUILD_DIR)/generated -O2 -Wall -fno-fast-math -ffp-contract=off
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE = "T64 IMEM Paging"
LDFLAGS += --wrap=debug_assert_func_f
N64_CFLAGS := $(filter-out -ffast-math,$(N64_CFLAGS)) -fno-fast-math -ffp-contract=off
CFLAGS += -DT64_BUILD_SHA=\"$(shell git rev-parse --short=8 HEAD)\"
RSPFLAGS := -march=mips1 -mabi=32 -Wa,--fatal-warnings -I$(N64_INST)/mips64-elf/include -nostdlib -nostartfiles -Wl,-Tpages.ld
ROM := $(BUILD_DIR)/rsp_imem_paging.z64
OBJS := $(BUILD_DIR)/main.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/t64_status.o
.PHONY: all test link-test host-test
all: $(ROM)
# Explicit packaging avoids n64.mk prepending BUILD_DIR to this absolute target.
$(ROM): $(BUILD_DIR)/rsp_imem_paging.elf
	$(N64_SYM) $< $<.sym
	cp $< $<.stripped
	$(N64_STRIP) -s $<.stripped
	$(N64_ELFCOMPRESS) -o $(dir $<) -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@.building.z64 --align 256 $<.stripped --align 8 $<.sym --align 8
	printf 'NZL' | dd of=$@.building.z64 bs=1 seek=59 conv=notrunc 2>/dev/null
	mv $@.building.z64 $@
$(BUILD_DIR)/rsp_imem_paging.elf: $(OBJS)
$(BUILD_DIR)/main.o: main.c abi.h $(BUILD_DIR)/generated/.stamp
$(BUILD_DIR)/generated/.stamp: $(BUILD_DIR)/pages.elf layout.json pack/main.go
	GO111MODULE=off go run ./pack -elf $(BUILD_DIR)/pages.elf -plan layout.json -out $(BUILD_DIR)/generated
	@touch $@
$(BUILD_DIR)/crash_recovery.o: ../crash_recovery.c ../crash_recovery.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/sc64aux.o: ../sc64aux.c ../sc64aux.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD_DIR)/t64_status.o: ../common/t64_status.c ../common/t64_status.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@
-include $(wildcard $(BUILD_DIR)/*.d)

$(BUILD_DIR)/pages.elf: rsp_pages.S pages.ld abi.h Makefile
	@mkdir -p $(BUILD_DIR)
	$(N64_CC) $(RSPFLAGS) -Wl,-Map=$(BUILD_DIR)/pages.map -o $@ rsp_pages.S
	$(N64_OBJDUMP) -d $@ > $(BUILD_DIR)/pages.disasm
	$(N64_SIZE) -A $@

test: all host-test link-test
host-test:
	GO111MODULE=off go test ./pack ./runner
link-test: $(BUILD_DIR)/pages.elf
	@if $(N64_CC) $(RSPFLAGS) -DBAD_CROSSREF -o $(BUILD_DIR)/bad-crossref.elf rsp_pages.S > $(BUILD_DIR)/bad-crossref.log 2>&1; then cat $(BUILD_DIR)/bad-crossref.log; exit 1; fi
	@rg -q 'prohibited cross reference' $(BUILD_DIR)/bad-crossref.log
	@if $(N64_CC) $(RSPFLAGS) -DBAD_RESIDENT -o $(BUILD_DIR)/bad-resident.elf rsp_pages.S > $(BUILD_DIR)/bad-resident.log 2>&1; then cat $(BUILD_DIR)/bad-resident.log; exit 1; fi
	@rg -q 'resident overlaps replaceable page' $(BUILD_DIR)/bad-resident.log
	@echo 'PASS: deterministic packer, log validation, and linker rejection checks'
